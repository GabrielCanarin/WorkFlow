# Background downloads: the models left after the core install, one at a time on their own thread.
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

from ..core.download_queue import DownloadQueue
from ..core.engine_cli import EnginePaths
from ..core.install_plan import finish_step, forget_download, model_step, record_download
from ..core.manifest import RemoteFile
from ..core.updates import UpdatePlan, owned_paths
from .fetch import Progress, download
from .files import Cancelled, DownloadCancelled, inside_real_root
from .install_state import read_state, update_state

Fetch = Callable[[RemoteFile, Path, Progress, Cancelled], Path]

Idle = Callable[[], bool]
Unload = Callable[[], None]

_JOIN_SECONDS = 2.0
# A stalled socket must not keep a stopped queue alive for the default minute.
_SOCKET_TIMEOUT_SECONDS = 10.0
_STAGED_SUFFIX = ".new"


@dataclass(frozen=True)
class QueueState:
    running: bool = False
    current: str | None = None
    done_bytes: int = 0
    total_bytes: int = 0
    error: str | None = None


class BackgroundDownloads:
    def __init__(  # noqa: PLR0913, PLR0917 - the queue, its folder and the update hooks
        self,
        files: list[RemoteFile],
        paths: EnginePaths,
        fetch: Fetch | None = None,
        updates: UpdatePlan = UpdatePlan(),  # noqa: B008 - frozen dataclass, safe as a default
        idle: Idle = lambda: True,
        idle_poll: float = 1.0,
        unload: Unload = lambda: None,
    ) -> None:
        self._queue = DownloadQueue(files)
        self._paths = paths
        self._fetch = fetch or partial(download, timeout=_SOCKET_TIMEOUT_SECONDS)
        self._unload = unload
        self._updates = list(updates.download)
        self._obsolete = list(updates.delete_after)
        self._idle = idle
        self._idle_poll = idle_poll
        self._lock = threading.Lock()
        total = sum(file.size for file in files) + sum(file.size for file in updates.download)
        self._state = QueueState(total_bytes=total)
        self._finished_bytes = 0
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> bool:
        with self._lock:
            if self._state.running or not self._has_work():
                return False
            self._cancel = threading.Event()
            self._state = replace(self._state, running=True, error=None)
            thread = threading.Thread(
                target=self._run,
                args=(self._cancel,),
                name="wf_create-background-downloads",
                daemon=True,
            )
            self._thread = thread
        thread.start()
        return True

    def prioritize(self, ids: list[str]) -> None:
        with self._lock:
            self._queue.prioritize(ids)

    def snapshot(self) -> QueueState:
        with self._lock:
            return self._state

    def stop(self) -> None:
        with self._lock:
            self._cancel.set()
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(_JOIN_SECONDS)

    def alive(self) -> bool:
        with self._lock:
            thread = self._thread
        return thread is not None and thread.is_alive()

    def _has_work(self) -> bool:
        return self._queue.next() is not None or bool(self._updates) or bool(self._obsolete)

    def _run(self, cancel: threading.Event) -> None:
        error = None
        try:
            while not cancel.is_set():
                with self._lock:
                    file = self._queue.next()
                if file is None:
                    break
                self._download(file, cancel)
            self._apply_updates(cancel)
        except DownloadCancelled:
            pass
        except Exception as failure:  # any worker failure becomes the reported error
            error = str(failure)
        finally:
            with self._lock:
                self._state = replace(self._state, running=False, current=None, error=error)

    def _download(self, file: RemoteFile, cancel: threading.Event) -> None:
        self._guard(cancel)
        if model_step(file.id) not in read_state(self._paths).done:
            with self._lock:
                self._state = replace(self._state, current=file.id)
            self._fetch(file, self._paths.root, self._progress(file), cancel.is_set)
            update_state(
                self._paths,
                lambda current: record_download(
                    finish_step(current, model_step(file.id)), file.target, file.sha256
                ),
            )
        with self._lock:
            self._queue.done(file.id)
            self._finished_bytes += file.size
            self._state = replace(self._state, done_bytes=self._finished_bytes)

    def _apply_updates(self, cancel: threading.Event) -> None:
        while self._updates and not cancel.is_set():
            self._replace(self._updates[0], cancel)
            self._updates.pop(0)
        if self._updates or not self._obsolete:
            return

        for target in self._obsolete:
            self._delete_owned(target, cancel)
        self._obsolete.clear()

    def _replace(self, file: RemoteFile, cancel: threading.Event) -> None:
        # The new copy is fetched and verified beside the old one; only then does it take its place.
        self._guard(cancel)
        staged = replace(file, target=file.target + _STAGED_SUFFIX)
        with self._lock:
            self._state = replace(self._state, current=file.id)
        self._fetch(staged, self._paths.root, self._progress(file), cancel.is_set)
        source, target = self._paths.root / staged.target, self._paths.root / file.target
        self._when_free(lambda: source.replace(target), cancel)
        update_state(
            self._paths,
            lambda current: record_download(
                finish_step(current, model_step(file.id)), file.target, file.sha256
            ),
        )
        with self._lock:
            self._finished_bytes += file.size
            self._state = replace(self._state, done_bytes=self._finished_bytes)

    def _when_free(self, action: Callable[[], object], cancel: threading.Event) -> None:
        # The engine maps models in memory: unload them, and try again later if Windows still
        # reports the file as open.
        while True:
            self._wait_until_idle(cancel)
            self._unload()
            try:
                action()
            except PermissionError:
                cancel.wait(self._idle_poll)
                continue
            return

    def _guard(self, cancel: threading.Event) -> None:
        if cancel.is_set():
            raise DownloadCancelled("Downloads stopped.")

    def _wait_until_idle(self, cancel: threading.Event) -> None:
        while True:
            self._guard(cancel)
            if self._idle():
                return
            cancel.wait(self._idle_poll)

    def _delete_owned(self, target: str, cancel: threading.Event) -> None:
        if target not in read_state(self._paths).downloaded:
            return
        real_root = Path(os.path.realpath(self._paths.root))
        for path in owned_paths({target: ""}, self._paths.root):
            if inside_real_root(path, real_root):
                self._when_free(lambda path=path: path.unlink(missing_ok=True), cancel)
        update_state(self._paths, lambda current: forget_download(current, target))

    def _progress(self, file: RemoteFile) -> Progress:
        def report(done: int, total: int) -> None:
            with self._lock:
                self._state = replace(
                    self._state, current=file.id, done_bytes=self._finished_bytes + done
                )

        return report
