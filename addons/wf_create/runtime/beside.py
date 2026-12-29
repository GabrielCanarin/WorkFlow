# A Blender that does steps of the retopology one after the other, beside the ones shown on the bar.
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Self

from .files import Cancelled
from .programs import GeometryWorker
from .retopology_part import PartRun


class Beside:
    def __init__(self, run: PartRun, worker: GeometryWorker) -> None:
        self._cancelled = run.cancelled
        # Tells the steps that nobody waits for them any more.
        self._failed = threading.Event()
        self.run = replace(run, worker=worker, cancelled=self._unwanted)

    def __enter__(self) -> Self:
        self._pool = ThreadPoolExecutor(1)
        return self

    def __exit__(self, failure: type[BaseException] | None, *_: object) -> None:
        if failure is not None:
            self._failed.set()
        self._pool.shutdown()

    def later(self, step: str, quads: int, *arguments: str) -> Future[None]:
        return self._pool.submit(self.run.step, step, quads, *arguments)

    def call(self, work: Callable[[Path, Cancelled], None], output: Path) -> Future[None]:
        # Something else than a step, in its turn.
        return self._pool.submit(work, output, self._unwanted)

    def _unwanted(self) -> bool:
        return self._failed.is_set() or self._cancelled()
