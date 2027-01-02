# Holds the strong corners of the shape in the quads that are laid out, in two ways at the same
# time, and keeps the one whose rows stay on them the longest.
import contextlib
import math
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
# What a side aims at, as a share of the quads that were asked for: the whole mesh gets fewer
# thinner rows than a side alone, so the middle of what it may end with.
_AIM = 1.02
# Narrow strips cannot be laid with fewer quads. With so many times those asked for, the count
# matters more than the rows.
_FAR_TOO_MANY = 1.2
# With fewer times those asked for than this, they are laid once more.
_TOO_FEW = 0.93

# Lays the plain quads into a file, with a share of those that were asked for.
Lay = Callable[[float, str], None]


class CornerRun:
    def __init__(
        self, run: PartRun, beside: Beside, asked: int | None, *, close: bool = False
    ) -> None:
        # `close` is for a mesh that is not to end with far fewer quads than asked for.
        self._run, self._beside, self._asked, self._close = run, beside, asked, close
        # The corners of each side of a twin, by its folder.
        self._turned: dict[str, Future[None]] = {}

    def read(self, given: Callable[[Path, Cancelled], None] | None = None) -> None:
        # `given` puts the corners somebody else reads into a file.
        if given is None:
            self._read = self._beside.later("corners", 0, "clean.npz", CORNERS)
        else:
            self._read = self._beside.call(given, self._run.path(CORNERS))

    def on_side(self, side: PartRun, name: int) -> None:
        # The corners as one side of a twin has them, beside what is made of it.
        files = ("surface.npz", CORNERS, "twin.npz", side.file(CORNERS))
        self._turned[side.folder] = self._beside.later("even", 0, str(name), *files)

    def follow(self, side: PartRun, quads: int) -> Future[None]:
        # Beside the plain quads, from the same plan.
        files = ("surface.npz", CORNERS, "flow.npz", "quads.npz", FOLLOWED)
        return self._beside.later("follow", quads, *map(side.file, files))

    def share_of(self, side: PartRun) -> float:
        # Of the quads that were asked for: how many to lay so that the mesh ends with about as many
        # once the thinner rows are in it, seen on that side and its reflection.
        if not self._asked:
            return 1.0
        self._turned[side.folder].result()
        count = self._firm(side, PLAIN, FIRM)
        return _AIM * self._asked / count if count > _MORE * self._asked else 1.0

    def held(
        self,
        lay: Lay,
        follow: Callable[[], None],
        following: Future[None],
        share: float | None = None,
    ) -> str:
        # The file of the best quads, with a row on every rim and the walls of thin plates apart.
        # `follow` ends the ones that follow the corners, if any do, and `following` makes them.
        # With a `share` that leaves room for the thinner rows, these stop where the room ends.
        most = _MORE * self._asked if share is not None and self._asked else math.inf
        share = 1.0 if share is None else share
        lay(share, PLAIN)
        self._read.result()
        count, best = self._firm(self._run, PLAIN, FIRM, most), FIRM
        many = bool(self._asked) and count > _MORE * self._asked
        ready = False

        def fewer() -> str:
            part = share * self._asked / count
            lay(part, _FEWER)
            came = self._firm(self._run, _FEWER, FIRM_FEWER)
            if self._close and came < _TOO_FEW * self._asked:
                # The thinner rows found less room than in the first ones.
                lay((part + share) / 2, _FEWER)
                self._firm(self._run, _FEWER, FIRM_FEWER, _MORE * self._asked)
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

    @staticmethod
    def _firm(run: PartRun, plain: str, firm: str, most: float = math.inf) -> int:
        quads = int(min(round(_ADDED * _count(run, plain)), most))
        files = ("surface.npz", "clean.npz", CORNERS, plain, firm)
        run.step("reinforce", quads, *map(run.file, files))
        return _count(run, firm)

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
