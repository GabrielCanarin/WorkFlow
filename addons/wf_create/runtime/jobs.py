# One background job at a time; the worker never touches bpy, the UI reads snapshots.
import threading
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto

from .files import Cancelled

Report = Callable[[float, str], None]


class Outcome(Enum):
    PENDING = auto()
    DONE = auto()
    CANCELLED = auto()
    FAILED = auto()


@dataclass(frozen=True)
class JobState:
    running: bool = False
    progress: float = 0.0
    message: str = ""
    error: str | None = None
    outcome: Outcome = Outcome.PENDING
    # Names the work, so the UI can tell which of its tasks is running.
    tag: str | None = None


class Job:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state = JobState()
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self._abort: Callable[[], None] | None = None

    def start(
        self,
        work: Callable[[Report, Cancelled], None],
        abort: Callable[[], None] | None = None,
        tag: str | None = None,
    ) -> bool:
        with self._lock:
            if self._state.running:
                return False
            self._cancel = threading.Event()
            self._state = JobState(running=True, tag=tag)
            self._abort = abort
            thread = threading.Thread(target=self._run, args=(work, self._cancel), daemon=True)
            self._thread = thread
        thread.start()
        return True

    def snapshot(self) -> JobState:
        with self._lock:
            return self._state

    def cancel(self) -> None:
        with self._lock:
            self._cancel.set()

    def abort(self) -> None:
        with self._lock:
            self._cancel.set()
            hook = self._abort
        if hook is not None:
            hook()

    def join(self, timeout: float) -> None:
        with self._lock:
            thread = self._thread
        if thread is not None:
            thread.join(timeout)

    def _run(self, work: Callable[[Report, Cancelled], None], cancel: threading.Event) -> None:
        def report(progress: float, message: str) -> None:
            with self._lock:
                self._state = JobState(True, progress, message, tag=self._state.tag)

        try:
            work(report, cancel.is_set)
        except Exception as error:  # any worker failure becomes the job error
            self._finish(cancel, str(error))
        else:
            self._finish(cancel, None)

    def _finish(self, cancel: threading.Event, error: str | None) -> None:
        with self._lock:
            self._abort = None
            progress, tag = self._state.progress, self._state.tag
            if cancel.is_set() and error is not None:
                self._state = JobState(False, progress, "Cancelled", None, Outcome.CANCELLED, tag)
            elif error is not None:
                self._state = JobState(False, progress, "Failed", error, Outcome.FAILED, tag)
            else:
                self._state = JobState(False, 1.0, "Done", None, Outcome.DONE, tag)
