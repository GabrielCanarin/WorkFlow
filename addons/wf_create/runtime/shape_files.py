# What is known of a shape while its retopology runs, as files somebody else makes meanwhile.
import time
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path

from .files import Cancelled
from .programs import ProgramCancelled

_POLL_SECONDS = 0.005


@dataclass(frozen=True)
class ShapeFiles:
    # What the steps `clean`, `corners` and `compare` write. No twin when both sides are made in one
    # go, whether they are alike or not.
    clean: Future[Path]
    corners: Future[Path]
    twin: Future[Path] | None
    # The lines the rows follow, by the names of `step_files.py`.
    guides: Future[Path]


def waited(file: Future[Path], cancelled: Cancelled) -> Path:
    while not file.done():
        if cancelled():
            raise ProgramCancelled("Cancelled.")
        time.sleep(_POLL_SECONDS)
    return file.result()
