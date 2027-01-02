# The surface of a mesh divided where the user cut it: one section for every part, and the seams
# between them.
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Self

import numpy

from ..core.mirror import Plane
from .cut_sides import Cut, MadeCut, on_both_sides, with_image
from .polylines import Line, above_mirror, point_tree, reflected, walked
from .surface_cut import Opened, cut_along
from .surface_tears import close_openings, closed_along
from .surface_topology import (
    Walls,
    connected,
    connected_labels,
    face_normals,
    half_edges,
    triangle_tree,
)

# A section with fewer quads than this is no part: one of the cuts around it is left out.
_FEWEST = 6
# In quads: a cut that is shorter than this has no room for a row of them, and is closed on both
# sides.
_SHORTEST = 2.0
# As a share of the size of the mesh: a section that goes this far over the mirror is on both sides
# of it.
_OVER = 0.005
# So many points of a mesh are enough to tell what is close to what.
_SOME = 50_000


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
    # Two sections of one part that are only apart because it is hollow.
    walls: list[tuple[int, int]]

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
        made = on_both_sides(cuts, mirror, points)
        while made:
            around = [number for number, cut in enumerate(made) if cut.around]
            opened = cut_along(points, triangles, [cut.line for cut in made], around)
            divided = _without_idle(opened)
            if divided is None:
                return None
            opened, own = divided
            walls = _walls(opened, own, made)
            needless = _needless(opened, own, connected(own.max() + 1, walls), count)
            if needless is None:
                return cls._with(opened, own, made, walls, mirror)._without_small_openings(count)
            made = [cut for cut in made if cut.number != made[needless].number]
        return None

    @classmethod
    def whole(cls, points: numpy.ndarray, triangles: numpy.ndarray, mirror: Plane | None) -> Self:
        # Nothing of it is cut off.
        sections = _placed([_only(points, triangles)], mirror)
        return cls(points, triangles, numpy.zeros(len(triangles), dtype=int), sections, [], [], [])

    @classmethod
    def _with(
        cls,
        opened: Opened,
        own: numpy.ndarray,
        cuts: Sequence[MadeCut],
        walls: list[tuple[int, int]],
        mirror: Plane | None,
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
        return cls(points, triangles, own, sections, seams, together, walls)

    def _without_small_openings(self, count: int) -> Self:
        # Something thin between two sections, like the lace of a boot, is closed at the cut. So are
        # the holes of the mesh, which nothing tells from a cut later on.
        area = float(face_normals(self.points, self.triangles)[1].sum())
        shortest = _SHORTEST * (area / count) ** 0.5
        left, sections = [], list(self.sections)
        for seam in self.seams:
            if not seam.line.closed or seam.line.length >= shortest:
                left.append(seam)
                continue
            for part in seam.parts:
                points, triangles = sections[part].points, sections[part].triangles
                points, triangles = closed_along(points, triangles, seam.line.points)
                sections[part] = replace(sections[part], points=points, triangles=triangles)
        for number, section in enumerate(sections):
            kept = [seam.line.points for seam in left if number in seam.parts]
            points, triangles = close_openings(
                section.points,
                section.triangles,
                shortest,
                numpy.concatenate(kept) if kept else None,
            )
            sections[number] = replace(section, points=points, triangles=triangles)
        return replace(self, sections=sections, seams=left)

    def parts(self) -> numpy.ndarray:
        # By section, which ones are in one part have the same number.
        return connected(len(self.sections), [*self.together, *self.walls])

    def halves_in(self, other: Self, mirror: Plane) -> list[bool]:
        # By section, whether its two sides are apart in the other one, which is the same mesh with
        # the cuts along the mirror as well.
        middles = self.points[self.triangles].mean(axis=1)
        walls = triangle_tree(other.points, other.triangles)
        own, above = other.own[walls.nearest(middles)[2]], above_mirror(middles, mirror) > 0
        found = []
        for number, section in enumerate(self.sections):
            sides = [own[(self.own == number) & side] for side in (above, ~above)]
            over = section.mirror is not None and all(map(len, sides))
            found.append(
                over and bool(numpy.diff([numpy.bincount(side).argmax() for side in sides]))
            )
        return found

    def shades(self) -> numpy.ndarray:
        # By section the number of the part it is in, where a part and its image have the same one.
        # The largest part is the first.
        count, part = len(self.sections), self.parts()
        mended = {part[one] for one, _ in self.together}
        # A part cut off along the mirror is right beside its image.
        beside = {seam.parts[0] for seam in self.seams if len(seam.parts) == 1}
        for number, section in enumerate(self.sections):
            if section.image_of in beside:
                continue
            if section.image_of is not None and part[number] not in mended:
                part[number] = part[section.image_of]
        areas = numpy.bincount(self.own, face_normals(self.points, self.triangles)[1], count)
        return largest_first(part, areas)


def largest_first(part: numpy.ndarray, sizes: numpy.ndarray) -> numpy.ndarray:
    # The same parts with other numbers. sizes: of what each number of a part is given for.
    total = numpy.bincount(part, sizes)
    rank = numpy.empty(len(total), dtype=numpy.int64)
    rank[numpy.argsort(-total, kind="stable")] = numpy.arange(len(total))
    return rank[part]


def _alike(line: Line, mirror: Plane | None, room: float) -> Line:
    # The surface is not quite the same on both sides of the mirror, and so are the ends of a cut.
    if mirror is None or line.closed:
        return line
    above = line.points[:, mirror.axis] - mirror.place
    over = above.min() < -room and above.max() > room
    return with_image(line, mirror)[0] if over else line


def _walls(opened: Opened, own: numpy.ndarray, cuts: Sequence[MadeCut]) -> list[tuple[int, int]]:
    # What is on the same side of the cuts through both walls of something.
    found, ways = [], _ways(opened, own)
    first = {(cut.group, cut.image): at for at, cut in reversed(list(enumerate(cuts)))}
    for at, cut in enumerate(cuts):
        leading = ways.get(first[cut.group, cut.image], {})
        if not cut.behind or not leading:
            continue
        for section, way in ways.get(at, {}).items():
            other = max(leading, key=lambda each: float(leading[each] @ way))
            if other != section:
                found.append((section, other))
    return found


def _ways(opened: Opened, own: numpy.ndarray) -> dict[int, dict[int, numpy.ndarray]]:
    # By cut the sections beside it, each with the way from the cut to it.
    beside = _triangles_beside(opened).ravel()
    middles = numpy.repeat(opened.points[opened.seams].mean(axis=1), 2, axis=0)
    ways = opened.points[opened.triangles[beside]].mean(axis=1) - middles
    kinds, kind = numpy.unique(
        numpy.stack((numpy.repeat(opened.lines, 2), own[beside]), axis=1),
        axis=0,
        return_inverse=True,
    )
    found: dict[int, dict[int, numpy.ndarray]] = {}
    for number, (cut, section) in enumerate(kinds.tolist()):
        found.setdefault(cut, {})[section] = ways[kind.reshape(-1) == number].sum(axis=0)
    return found


def _without_idle(opened: Opened) -> tuple[Opened, numpy.ndarray] | None:
    # Without the cuts that divide nothing, like one alone through a handle, and with the section of
    # every triangle.
    while len(opened.seams):
        own = _sections_of(opened)
        idle = numpy.equal(*_beside(opened, own).T)
        if not idle.any():
            return opened, own
        opened = opened.without(idle)
    return None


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


def _needless(opened: Opened, own: numpy.ndarray, part: numpy.ndarray, count: int) -> int | None:
    # A cut around a section that is too small, the shortest one there. part: by section the one it
    # is in, whose other sections make up for it. Not for a speck that one cut goes around: the
    # others divide as much without that one.
    sides = _beside(opened, own)
    areas = numpy.bincount(own, face_normals(opened.points, opened.triangles)[1])
    beside = numpy.stack((sides.ravel(), numpy.repeat(opened.lines, 2)))
    alone = numpy.bincount(numpy.unique(beside, axis=1)[0], minlength=len(areas)) == 1
    sizes = numpy.where(alone, areas, numpy.bincount(part, areas)[part])
    small = numpy.flatnonzero(sizes * count < _FEWEST * areas.sum())
    if not len(small):
        return None
    around = numpy.isin(sides, small).any(axis=1)
    ends = opened.points[opened.seams[around]]
    lengths = numpy.linalg.norm(ends[:, 0] - ends[:, 1], axis=1)
    numbers = opened.lines[around]
    total = numpy.bincount(numbers, lengths)
    return int(min(numpy.unique(numbers).tolist(), key=lambda number: total[number]))


def _beside(opened: Opened, own: numpy.ndarray) -> numpy.ndarray:
    # The section on each side of every edge of the cuts, the lower number first.
    return numpy.sort(own[_triangles_beside(opened)], axis=1)


def _triangles_beside(opened: Opened) -> numpy.ndarray:
    count = len(opened.points)
    sides = numpy.sort(opened.same[half_edges(opened.triangles)], axis=1)
    names = sides[:, 0] * count + sides[:, 1]
    seams = numpy.sort(opened.seams, axis=1)
    wanted = seams[:, 0] * count + seams[:, 1]
    there = numpy.flatnonzero(numpy.isin(names, wanted))
    there = there[numpy.argsort(names[there], kind="stable")]
    first = numpy.searchsorted(names[there], wanted)
    return numpy.stack((there[first], there[first + 1]), axis=1) // 3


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
    above = [above_mirror(each.points, mirror) for each in sections]
    found, kept = [], {}
    for number, (section, away) in enumerate(zip(sections, above, strict=True)):
        if away.min() < -_OVER * size and away.max() > _OVER * size:
            found.append(replace(section, mirror=mirror))
            continue
        found.append(section)
        if away.mean() > 0:
            kept[number] = section.points.mean(axis=0)
    for number in range(len(found)):
        if kept and found[number].mirror is None and number not in kept:
            here = reflected(sections[number].points, mirror).mean(axis=0)
            twin = min(kept, key=lambda other: numpy.linalg.norm(kept[other] - here))
            found[number] = replace(found[number], image_of=twin)
    return found


def _side(points: numpy.ndarray, mirror: Plane) -> float:
    # Above zero on the side that is made, and zero for what is on both.
    above = above_mirror(points, mirror)
    return 0.0 if above.min() < 0 < above.max() or not above.any() else float(above.mean())
