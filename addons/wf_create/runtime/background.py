# Background downloads: the models left after the core install, one at a time on their own thread.
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from ..core.download_queue import DownloadQueue
from ..core.engine_cli import EnginePaths
from ..core.install_plan import finish_step, record_download
from ..core.manifest import RemoteFile
from .fetch import Cancelled, DownloadCancelled, Progress, download
from .install_state import read_state, update_state

Fetch = Callable[[RemoteFile, Path, Progress, Cancelled], Path]

_JOIN_SECONDS = 2.0


@dataclass(frozen=True)
class QueueState:
    running: bool = False
    current: str | None = None
    done_bytes: int = 0
    total_bytes: int = 0
    error: str | None = None


class BackgroundDownloads:
    def __init__(
        self, files: list[RemoteFile], paths: EnginePaths, fetch: Fetch = download
    ) -> None:
        self._queue = DownloadQueue(files)
        self._paths = paths
        self._fetch = fetch
        self._lock = threading.Lock()
        self._state = QueueState(total_bytes=sum(file.size for file in files))
        self._finished_bytes = 0
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> bool:
        with self._lock:
            if self._state.running or self._queue.next() is None:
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

    def _run(self, cancel: threading.Event) -> None:
        error = None
        try:
            while not cancel.is_set():
                with self._lock:
                    file = self._queue.next()
                if file is None:
                    break
                self._download(file, cancel)
        except DownloadCancelled:
            pass
        except Exception as failure:  # any worker failure becomes the reported error
            error = str(failure)
        finally:
            with self._lock:
                self._state = replace(self._state, running=False, current=None, error=error)

    def _download(self, file: RemoteFile, cancel: threading.Event) -> None:
        if f"model:{file.id}" not in read_state(self._paths).done:
            with self._lock:
                self._state = replace(self._state, current=file.id)
            self._fetch(file, self._paths.root, self._progress(file), cancel.is_set)
            update_state(
                self._paths,
                lambda current: record_download(
                    finish_step(current, f"model:{file.id}"), file.target
                ),
            )
        with self._lock:
            self._queue.done(file.id)
            self._finished_bytes += file.size
            self._state = replace(self._state, done_bytes=self._finished_bytes)

    def _progress(self, file: RemoteFile) -> Progress:
        def report(done: int, total: int) -> None:
            with self._lock:
                self._state = replace(
                    self._state, current=file.id, done_bytes=self._finished_bytes + done
                )

        return report
