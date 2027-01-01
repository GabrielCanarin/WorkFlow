# Retopologies one after the other in Blenders that stay open, each begun before all is known of its
# shape: opening them takes seconds that nobody has to wait for.
import contextlib
import shutil
import threading
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Self

from .programs import GeometryWorker
from .retopology import Quads, Retopology, retopologize, workers_wanted

_LOGS = ".txt"


class WarmEngine:
    def __init__(self, blender: Sequence[str], work: Path) -> None:
        # `work` is a folder of its own, and everything in it goes.
        self._blender, self.folder = tuple(blender), work
        self._opened = contextlib.ExitStack()
        self.workers: tuple[GeometryWorker, ...] = ()
        self._running: Future[Quads] | None = None
        self._ran = False
        self._stopped = threading.Event()

    def __enter__(self) -> Self:
        self.folder.mkdir(parents=True, exist_ok=True)
        _emptied(self.folder)
        with contextlib.ExitStack() as opened:
            wanted = workers_wanted(self._blender, self.folder)
            self.workers = tuple(opened.enter_context(worker) for worker in wanted)
            self._pool = opened.enter_context(ThreadPoolExecutor(1))
            self._opened = opened.pop_all()
        return self

    def __exit__(self, *failure: object) -> None:
        self.stop()
        self._opened.__exit__(*failure)

    def start(self, task: Retopology) -> Future[Quads]:
        # In the work folder and the Blenders of this engine, whatever the task says of them. The
        # one before is stopped. Before the first one the Blenders are at work for somebody else.
        self.stop()
        if self._ran:
            for worker in self.workers:
                worker.ready_again()
        self._ran = True
        _emptied(self.folder, but=_LOGS)
        self._stopped = stopped = threading.Event()
        task = replace(task, blender=self._blender, work=self.folder, opened=self.workers)
        self._running = self._pool.submit(retopologize, task, _untold, stopped.is_set)
        return self._running

    def stop(self) -> None:
        # Its files are free once this returns.
        self._stopped.set()
        if self._running is not None:
            self._running.exception()
            self._running = None


def _untold(_share: float, _message: str) -> None:
    pass


def _emptied(folder: Path, but: str = "") -> None:
    for path in folder.iterdir():
        if path.is_dir():
            shutil.rmtree(path)
        elif not but or path.suffix != but:
            path.unlink()
