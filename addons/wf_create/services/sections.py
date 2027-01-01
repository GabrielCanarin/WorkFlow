# The surface of a mesh divided where the user cut it: one section for every part, and the seams
# between them.
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Self

import numpy

from ..core.mirror import Plane
from .polylines import Line, point_tree, reflected, walked
from .surface_cut import Opened, cut_along
from .surface_drawn import kept_part, repeated
from .surface_topology import (
    Walls,
    connected_labels,
    face_normals,
    half_edges,
    triangle_tree,
)

# A section with fewer quads than this is no part: one of the cuts around it is left out.
_FEWEST = 6
# As a share of the size of the mesh: a section that goes this far over the mirror is on both sides
# of it, and a cut that goes no farther from it runs along it.
_OVER = 0.005
# Two cuts drawn by hand are each other's image when they are as close as this share of their
# length, which may differ so much.
_SAME_PLACE, _SAME_LENGTH = 1 / 6, 0.3
# So many points of a mesh are enough to tell what is close to what.
_SOME = 50_000


@dataclass(frozen=True)
class Cut:
    line: Line
    # Whether its image across the mirror is no cut.
    alone: bool = False
    # Whether it was drawn around a place, which stays whole: the cuts before it stop there.
    around: bool = False


@dataclass(frozen=True)
class _Made:
    line: Line
    # An image the user does not want is made too, and put together again in the end.
    wanted: bool
    around: bool


@dataclass(frozen=True)
class CutSeam:
    # Where a cut goes, and the section on each side of it, which may be the same one.
    line: Line
    parts: tuple[int, ...]


@dataclass(frozen=True)
class Section:
    points: numpy.ndarray
    triangles: numpy.ndarray
    # The mirror, where the section is on both sides of it.
    mirror: Plane | None = None
    # The number of the section it is the image of.
    image_of: int | None = None

    @property
    def walls(self) -> Walls:
        return triangle_tree(self.points, self.triangles)


@dataclass(frozen=True)
class Divided:
    points: numpy.ndarray
    triangles: numpy.ndarray
    # By triangle the number of its section.
    own: numpy.ndarray
    sections: list[Section]
    # Where two sections meet, without those that are only the image of another one.
    seams: list[CutSeam]
    # The two sections beside every cut that the user does not want.
    together: list[tuple[int, int]]

    @classmethod
    def of(
        cls,
        points: numpy.ndarray,
        triangles: numpy.ndarray,
        cuts: Sequence[Cut],
        mirror: Plane | None,
        count: int,
    ) -> Self | None:
        # count: how many quads all of it gets. None where no cut goes through.
        made = _on_both_sides(_flat(cuts, mirror, points), mirror)
        while made:
            around = [number for number, cut in enumerate(made) if cut.around]
            opened = cut_along(points, triangles, [cut.line for cut in made], around)
            if not len(opened.seams):
                return None
            own = _sections_of(opened)
            needless = _needless(opened, own, count)
            if needless is None:
                return cls._with(opened, own, made, mirror)
            made = [cut for number, cut in enumerate(made) if number != needless]
        return None

    @classmethod
    def whole(cls, points: numpy.ndarray, triangles: numpy.ndarray, mirror: Plane | None) -> Self:
        # Nothing of it is cut off.
        sections = _placed([_only(points, triangles)], mirror)
        return cls(points, triangles, numpy.zeros(len(triangles), dtype=int), sections, [], [])

    @classmethod
    def _with(
        cls, opened: Opened, own: numpy.ndarray, cuts: Sequence[_Made], mirror: Plane | None
    ) -> Self:
        points, triangles = opened.points, opened.triangles
        sections = [_only(points, triangles[own == each]) for each in range(own.max() + 1)]
        sections = _placed(sections, mirror)
        room = _OVER * float(numpy.ptp(points, axis=0).max())
        seams, together = [], []
        for number, seam in _seams(opened, own):
            if not cuts[number].wanted:
                together.append(seam.parts)
            made = tuple(part for part in seam.parts if sections[part].image_of is None)
            if made and (mirror is None or _side(seam.line.points, mirror) >= 0):
                seams.append(CutSeam(_alike(seam.line, mirror, room), made))
        return cls(points, triangles, own, sections, seams, together)

    def shades(self) -> numpy.ndarray:
        # By section the number of the part it is in, where a part and its image have the same one.
        # The largest part is the first.
        count = len(self.sections)
        first, second = numpy.array(self.together, dtype=numpy.int64).reshape(-1, 2).T
        part = connected_labels(count, first, second)
        alone = numpy.bincount(part, minlength=count)[part] == 1
        # A part cut off along the mirror is right beside its image.
        beside = {seam.parts[0] for seam in self.seams if len(seam.parts) == 1}
        for number, section in enumerate(self.sections):
            if section.image_of in beside:
                continue
            if section.image_of is not None and alone[number]:
                part[number] = part[section.image_of]
        areas = numpy.bincount(self.own, face_normals(self.points, self.triangles)[1], count)
        sizes = numpy.bincount(part, areas, count)
        rank = numpy.empty(count, dtype=numpy.int64)
        rank[numpy.argsort(-sizes, kind="stable")] = numpy.arange(count)
        return rank[part]


def along_mirror(cut: Cut, mirror: Plane | None, points: numpy.ndarray) -> bool:
    # points: those of the mesh.
    if mirror is None:
        return False
    away = numpy.abs(cut.line.points[:, mirror.axis] - mirror.place).max()
    return bool(away < _OVER * numpy.ptp(points, axis=0).max())


def _flat(cuts: Sequence[Cut], mirror: Plane | None, points: numpy.ndarray) -> list[Cut]:
    # One along the mirror goes exactly along it.
    found = []
    for cut in cuts:
        places = cut.line.points.copy()
        if along_mirror(cut, mirror, points):
            places[:, mirror.axis] = mirror.place
        found.append(replace(cut, line=replace(cut.line, points=places)))
    return found


def _on_both_sides(cuts: Sequence[Cut], mirror: Plane | None) -> list[_Made]:
    # Both sides of the mirror are made alike, so both of them are cut.
    if mirror is None:
        return [_Made(cut.line, wanted=True, around=cut.around) for cut in cuts]
    found: list[_Made] = []
    for cut in cuts:
        line, *image = _with_image(cut.line, mirror)
        unwanted = (at for at, other in enumerate(found) if not other.wanted)
        twin = next((at for at in unwanted if _same(line, found[at].line)), None)
        if twin is not None:
            # The user drew the other side as well.
            found[twin] = replace(found[twin], wanted=True)
            continue
        found.append(_Made(line, True, cut.around))
        found += [_Made(other, not cut.alone, cut.around) for other in image]
    return found


def _with_image(line: Line, mirror: Plane) -> list[Line]:
    # One line where it goes over the mirror.
    above = mirror.side * (line.points[:, mirror.axis] - mirror.place)
    if not above.any():
        return [line]
    if not line.closed and above.min() < 0 < above.max():
        line = max(kept_part(line, mirror), key=lambda part: part.length)
    return repeated(line, mirror)


def _alike(line: Line, mirror: Plane | None, room: float) -> Line:
    # The surface is not quite the same on both sides of the mirror, and so are the ends of a cut.
    if mirror is None or line.closed:
        return line
    above = line.points[:, mirror.axis] - mirror.place
    over = above.min() < -room and above.max() > room
    return _with_image(line, mirror)[0] if over else line


def _same(line: Line, other: Line) -> bool:
    away = numpy.linalg.norm(line.points.mean(axis=0) - other.points.mean(axis=0))
    alike = abs(line.length - other.length) < _SAME_LENGTH * other.length
    return bool(alike and away < _SAME_PLACE * other.length)


def _sections_of(opened: Opened) -> numpy.ndarray:
    # By triangle the number of its section. A loose piece that no cut goes through belongs to the
    # section it is closest to.
    points, triangles = opened.points, opened.triangles
    first, second = triangles[:, [0, 1]].ravel(), triangles[:, [1, 2]].ravel()
    piece = connected_labels(len(points), first, second)
    cut = numpy.zeros(len(points), dtype=bool)
    cut[piece[numpy.isin(opened.same, opened.seams)]] = True
    own = piece[triangles[:, 0]]
    loose = numpy.unique(own[~cut[own]])
    if len(loose):
        beside = numpy.flatnonzero(cut[piece])
        beside = numpy.random.default_rng(0).permutation(beside)[:_SOME]
        places, goal = point_tree(points[beside]), numpy.arange(len(points))
        for number in loose.tolist():
            away = places.nearest(points[triangles[own == number]].mean(axis=1))
            goal[number] = piece[beside[away[0][away[1].argmin()]]]
        own = goal[own]
    return numpy.unique(own, return_inverse=True)[1].reshape(-1)


def _needless(opened: Opened, own: numpy.ndarray, count: int) -> int | None:
    # A cut around a section that is too small, the shortest one there.
    areas = numpy.bincount(own, face_normals(opened.points, opened.triangles)[1])
    small = numpy.flatnonzero(areas * count < _FEWEST * areas.sum())
    if not len(small):
        return None
    sides = _beside(opened, own)
    around = numpy.isin(sides, small).any(axis=1)
    ends = opened.points[opened.seams[around]]
    lengths = numpy.linalg.norm(ends[:, 0] - ends[:, 1], axis=1)
    numbers = opened.lines[around]
    total = numpy.bincount(numbers, lengths)
    return int(min(numpy.unique(numbers).tolist(), key=lambda number: total[number]))


def _beside(opened: Opened, own: numpy.ndarray) -> numpy.ndarray:
    # The section on each side of every edge of the cuts, the lower number first.
    count = len(opened.points)
    sides = numpy.sort(opened.same[half_edges(opened.triangles)], axis=1)
    names = sides[:, 0] * count + sides[:, 1]
    seams = numpy.sort(opened.seams, axis=1)
    wanted = seams[:, 0] * count + seams[:, 1]
    there = numpy.flatnonzero(numpy.isin(names, wanted))
    there = there[numpy.argsort(names[there], kind="stable")]
    of_side = own[there // 3]
    first = numpy.searchsorted(names[there], wanted)
    return numpy.sort(numpy.stack((of_side[first], of_side[first + 1]), axis=1), axis=1)


def _seams(opened: Opened, own: numpy.ndarray) -> list[tuple[int, CutSeam]]:
    # Each with the number of its cut. One that other cuts go over is as many as the stretches
    # between them.
    sides, found = _beside(opened, own), []
    kinds, kind = numpy.unique(
        numpy.column_stack((opened.lines, sides)), axis=0, return_inverse=True
    )
    for number, (cut, first, second) in enumerate(kinds.tolist()):
        edges = opened.seams[kind.reshape(-1) == number]
        found += [(cut, CutSeam(line, (first, second))) for line in walked(opened.points, edges)]
    return found


def _only(points: numpy.ndarray, triangles: numpy.ndarray) -> Section:
    used, own = numpy.unique(triangles, return_inverse=True)
    return Section(points[used], own.reshape(-1, 3))


def _placed(sections: Sequence[Section], mirror: Plane | None) -> list[Section]:
    # What is known of each one and the mirror.
    if mirror is None:
        return list(sections)
    size = max(float(numpy.ptp(section.points, axis=0).max()) for section in sections)
    above = [mirror.side * (each.points[:, mirror.axis] - mirror.place) for each in sections]
    found, kept = [], {}
    for number, (section, away) in enumerate(zip(sections, above, strict=True)):
        if away.min() < -_OVER * size and away.max() > _OVER * size:
            found.append(replace(section, mirror=mirror))
            continue
        found.append(section)
        if away.mean() > 0:
            kept[number] = section.points.mean(axis=0)
    for number in range(len(found)):
        if found[number].mirror is None and number not in kept:
            here = reflected(sections[number].points, mirror).mean(axis=0)
            twin = min(kept, key=lambda other: numpy.linalg.norm(kept[other] - here))
            found[number] = replace(found[number], image_of=twin)
    return found


def _side(points: numpy.ndarray, mirror: Plane) -> float:
    # Above zero on the side that is made, and zero for what is on both.
    above = mirror.side * (points[:, mirror.axis] - mirror.place)
    return 0.0 if above.min() < 0 < above.max() or not above.any() else float(above.mean())
