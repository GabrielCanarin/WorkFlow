# Holds the strong corners of the shape in the quads that are laid out, with no more of these than
# were asked for.
from collections.abc import Callable

import numpy

from .beside import Beside
from .retopology_part import PartRun

CORNERS = "corners.npz"
PLAIN, FIRM = "fitted.npz", "reinforced.npz"
FINISHED = "finished.npz"
# How many quads the thinner rows may add to the plain ones, and how many more than asked for the
# mesh may end with.
_ADDED, _MORE = 1.2, 1.125
# Rows are taken out whole, so the plain quads end under their number by about this much.
_UNDER = 0.03

# Lays the plain quads, with a share of those that were asked for.
Lay = Callable[[float], None]


class CornerRun:
    def __init__(self, run: PartRun, beside: Beside, asked: int | None) -> None:
        self._run, self._beside, self._asked = run, beside, asked

    def read(self) -> None:
        self._read = self._beside.later("corners", 0, "clean.npz", CORNERS)

    def held(self, lay: Lay) -> str:
        # The file of the best quads, with a row on every rim and the walls of thin plates apart.
        files = ("surface.npz", "clean.npz", CORNERS, self._best(lay), FINISHED)
        self._run.step("finish", 0, *files)
        return FINISHED

    def _best(self, lay: Lay) -> str:
        lay(1.0)
        self._read.result()
        count = self._firm()
        share = (1 + _UNDER) * _count(self._run, PLAIN) / count
        if self._asked and count > _MORE * self._asked and share < 1:
            lay(share)
            self._firm()
        return FIRM

    def _firm(self) -> int:
        most = round(_ADDED * _count(self._run, PLAIN))
        files = ("surface.npz", "clean.npz", CORNERS, PLAIN, FIRM)
        self._run.step("reinforce", most, *files)
        return _count(self._run, FIRM)


def _count(run: PartRun, name: str) -> int:
    with numpy.load(run.path(name)) as mesh:
        return len(mesh["quads"])
