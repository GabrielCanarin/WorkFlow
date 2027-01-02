# The cuts the user made on both sides of a mirror: the two sides of a mesh are made alike, so a cut
# on one of them is there on the other one as well.
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Protocol

import numpy

from ..core.mirror import Plane
from .polylines import Line, above_mirror
from .surface_drawn import kept_part, repeated

# As a share of the size of the mesh: a cut that goes no farther from the mirror runs along it.
_ON_IT = 0.005
# Two cuts drawn by hand are each other's image when they are as close as this share of their
# length, which may differ so much, and the same one when they are this close.
_IMAGE_PLACE, _SAME_PLACE, _SAME_LENGTH = 1 / 6, 0.02, 0.3


@dataclass(frozen=True)
class Cut:
    line: Line
    # Whether its image across the mirror is no cut.
    alone: bool = False
    # Whether it was drawn around a place, which stays whole: the cuts before it stop there.
    around: bool = False
    # Whether it goes through another wall of the same thing as the one before it, like the inside
    # of a cup.
    behind: bool = False


@dataclass(frozen=True)
class MadeCut:
    line: Line
    # An image the user does not want is made too, and put together again in the end.
    wanted: bool
    around: bool
    behind: bool
    # The cuts through all the walls of one thing have the same number, and so have their images.
    group: int
    # Which of the cuts it is, or is the image of.
    number: int
    image: bool = False


class Walled(Protocol):
    @property
    def behind(self) -> bool: ...


def walls_of[Each: Walled](cuts: Sequence[Each]) -> list[list[Each]]:
    # Each cut with the ones behind it.
    found: list[list[Each]] = []
    for cut in cuts:
        if cut.behind and found:
            found[-1].append(cut)
        else:
            found.append([cut])
    return found


def along_mirror(cut: Cut, mirror: Plane | None, points: numpy.ndarray) -> bool:
    # points: those of the mesh.
    if mirror is None:
        return False
    away = numpy.abs(cut.line.points[:, mirror.axis] - mirror.place).max()
    return bool(away < _ON_IT * numpy.ptp(points, axis=0).max())


def on_both_sides(
    cuts: Sequence[Cut], mirror: Plane | None, points: numpy.ndarray
) -> list[MadeCut]:
    # points: those of the mesh. What runs along the mirror goes exactly along it.
    found: list[MadeCut] = []
    for number, (group, cut) in enumerate(_numbered(walls_of(cuts))):
        line = cut.line
        if along_mirror(cut, mirror, points):
            places = line.points.copy()
            places[:, mirror.axis] = mirror.place
            line = replace(line, points=places)
        line, *image = [line] if mirror is None else with_image(line, mirror)
        if _drawn_twice(found, line, image if not cut.alone else []):
            continue
        made = MadeCut(line, True, cut.around, cut.behind, group, number)
        found.append(made)
        found += [replace(made, line=other, wanted=not cut.alone, image=True) for other in image]
    return found


def _numbered(groups: Sequence[Sequence[Cut]]) -> list[tuple[int, Cut]]:
    return [(number, cut) for number, walls in enumerate(groups) for cut in walls]


def _drawn_twice(found: list[MadeCut], line: Line, image: Sequence[Line]) -> bool:
    # Whether the user drew the other side of a cut that was on one side alone, which is wanted now.
    for at, other in enumerate(found):
        if other.wanted:
            continue
        again = any(_same(each, other.line, _SAME_PLACE) for each in image)
        if again or _same(line, other.line, _IMAGE_PLACE):
            found[at] = replace(other, wanted=True)
            return True
    return False


def with_image(line: Line, mirror: Plane) -> list[Line]:
    # One line where it goes over the mirror.
    above = above_mirror(line.points, mirror)
    if not above.any():
        return [line]
    if not line.closed and above.min() < 0 < above.max():
        line = max(kept_part(line, mirror), key=lambda part: part.length)
    return repeated(line, mirror)


def _same(line: Line, other: Line, place: float) -> bool:
    away = numpy.linalg.norm(line.points.mean(axis=0) - other.points.mean(axis=0))
    alike = abs(line.length - other.length) < _SAME_LENGTH * other.length
    return bool(alike and away < place * other.length)
