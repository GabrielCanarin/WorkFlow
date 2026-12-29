# Holds the strong corners of the shape in the quads that are laid out, in two ways at the same
# time, and keeps the one whose rows stay on them the longest.
import contextlib
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path

import numpy

from .beside import Beside
from .files import Cancelled
from .programs import ProgramError
from .retopology_part import PartRun

CORNERS = "corners.npz"
PLAIN, FIRM, FOLLOWED = "fitted.npz", "reinforced.npz", "followed.npz"
# The plain quads laid again with fewer, and the same with the thinner rows.
_FEWER, FIRM_FEWER = "fitted_fewer.npz", "reinforced_fewer.npz"
_FINISHED = "finished.npz"
# How many quads the thinner rows may add to the plain ones, and how many more than asked for the
# mesh may end with.
_ADDED, _MORE = 1.2, 1.04
# Narrow strips cannot be laid with fewer quads. With so many times those asked for, the count
# matters more than the rows.
_FAR_TOO_MANY = 1.2

# Lays the plain quads into a file, with a share of those that were asked for.
Lay = Callable[[float, str], None]


class CornerRun:
    def __init__(self, run: PartRun, beside: Beside, asked: int | None) -> None:
        self._run, self._beside, self._asked = run, beside, asked

    def read(self, given: Callable[[Path, Cancelled], None] | None = None) -> None:
        # `given` puts the corners somebody else reads into a file.
        if given is None:
            self._read = self._beside.later("corners", 0, "clean.npz", CORNERS)
        else:
            self._read = self._beside.call(given, self._run.path(CORNERS))

    def on_side(self, side: PartRun, name: int) -> None:
        # The corners as one side of a twin has them, beside what is made of it.
        files = ("surface.npz", CORNERS, "twin.npz", side.file(CORNERS))
        self._beside.later("even", 0, str(name), *files)

    def follow(self, side: PartRun, quads: int) -> Future[None]:
        # Beside the plain quads, from the same plan.
        files = ("surface.npz", CORNERS, "flow.npz", "quads.npz", FOLLOWED)
        return self._beside.later("follow", quads, *map(side.file, files))

    def held(self, lay: Lay, follow: Callable[[], None], following: Future[None]) -> str:
        # The file of the best quads, with a row on every rim and the walls of thin plates apart.
        # `follow` ends the ones that follow the corners, if any do, and `following` makes them.
        lay(1.0, PLAIN)
        self._read.result()
        count, best = self._firm(PLAIN, FIRM), FIRM
        many = bool(self._asked) and count > _MORE * self._asked
        ready = False

        def fewer() -> str:
            lay(self._asked / count, _FEWER)
            self._firm(_FEWER, FIRM_FEWER)
            return FIRM_FEWER

        # There is nothing else to do until those are ready, and most of the time they lose.
        with contextlib.suppress(ProgramError):
            if many and not following.done():
                best = fewer()
            if not (many and best == FIRM) and not following.done():
                self._finish(best)
                ready = True
        # Without them there are still the plain ones.
        with contextlib.suppress(ProgramError):
            follow()
            if self._run.path(FOLLOWED).is_file() and self._follows_better():
                best, ready, many = FOLLOWED, False, False
        if many and best == FIRM:
            best = fewer()
        if best != FOLLOWED and self._follows_with_fewer(best):
            best, ready = FOLLOWED, False
        if not ready:
            self._finish(best)
        return _FINISHED

    def _finish(self, best: str) -> None:
        self._run.step("finish", 0, "surface.npz", "clean.npz", CORNERS, best, _FINISHED)

    def _firm(self, plain: str, firm: str) -> int:
        most = round(_ADDED * _count(self._run, plain))
        self._run.step("reinforce", most, "surface.npz", "clean.npz", CORNERS, plain, firm)
        return _count(self._run, firm)

    def _follows_better(self) -> bool:
        self._run.step("choose", 0, CORNERS, FIRM, FOLLOWED, "better.npy")
        return bool(numpy.load(self._run.path("better.npy")))

    def _follows_with_fewer(self, best: str) -> bool:
        if not self._asked or not self._run.path(FOLLOWED).is_file():
            return False
        quads = _count(self._run, best)
        return quads > _FAR_TOO_MANY * self._asked and _count(self._run, FOLLOWED) < quads


def _count(run: PartRun, name: str) -> int:
    with numpy.load(run.path(name)) as mesh:
        return len(mesh["quads"])
