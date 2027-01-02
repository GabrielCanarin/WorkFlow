# The cuts of a torn mesh on the mended surface that takes its place. What was many short cuts, one
# through every shred, is one there: it goes where the same two sides of the mesh meet.
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Self

import numpy

from ..core.mirror import Plane
from .cut_sides import Cut
from .polylines import (
    Line,
    Spots,
    above_mirror,
    point_tree,
    resampled,
    smoothed,
    tangents,
    walked,
)
from .sections import Divided
from .surface_topology import (
    Surface,
    blur_rounds,
    connected,
    cross,
    grown,
    neighbour_mean,
    triangle_tree,
    unit,
)

# A mesh is its points and its triangles.
type Mesh = tuple[numpy.ndarray, numpy.ndarray]

# In quads: how far what is known of a place is shared with the ones beside it, for a border that is
# no ragged line, and how far the border itself is smoothed.
_SHARED, _SMOOTHED = 0.4, 0.35
# In parts of the length of a cut: how closely it is looked at for others that cross it.
_STEPS = 200
# In quads: how far beside a cut is the same wall, how far along the surface from there its sides
# are told by the cut, and how much of a cut tells which way is left.
_BESIDE, _AROUND, _CALM = 1.0, 4.0, 1.0
# In quads: how close together the places of a cut are, and how far beside it its sides are seen.
_CLOSE = 0.1
# As a share of its length: a border that is farther than this from the cuts is none of them.
_ALONG = 1 / 16


@dataclass(frozen=True)
class _Places:
    # Where the cuts go: each place with the number of its cut, the way to the left of it and the
    # section on its left and on its right.
    tree: Spots
    points: numpy.ndarray
    numbers: numpy.ndarray
    left: numpy.ndarray
    beside: numpy.ndarray

    @classmethod
    def of(cls, lines: dict[int, Line], divided: Divided, quad: float) -> Self:
        lines = {number: resampled(line, _CLOSE * quad) for number, line in lines.items()}
        points = numpy.concatenate([line.points for line in lines.values()])
        numbers = numpy.repeat(list(lines), [len(line.points) for line in lines.values()])
        walls = triangle_tree(divided.points, divided.triangles)
        ahead = numpy.concatenate([tangents(line) for line in lines.values()])
        across = unit(cross(walls.nearest(points)[1].astype(float), ahead))
        left = numpy.concatenate(
            [_calm(across[numbers == number], lines[number].closed) for number in lines]
        )
        beside = numpy.zeros((len(points), 2), dtype=int)
        for column, way in enumerate((left, -left)):
            own = divided.own[walls.nearest(points + _CLOSE * quad * way)[2]]
            for number in lines:
                beside[numbers == number, column] = numpy.bincount(own[numbers == number]).argmax()
        return cls(point_tree(points), points, numbers, left, beside)

    def most_beside(self, line: Line) -> int:
        # The number of the cut that most of the line takes the place of.
        return int(numpy.bincount(self.numbers[self.tree.nearest(line.points)[0]]).argmax())

    def sections_at(self, points: numpy.ndarray) -> numpy.ndarray:
        # Of each point the section on its side of the closest cut.
        nearest = self.tree.nearest(points)[0]
        on_left = ((points - self.points[nearest]) * self.left[nearest]).sum(axis=1) > 0
        return self.beside[nearest, numpy.where(on_left, 0, 1)]


def _calm(ways: numpy.ndarray, closed: bool) -> numpy.ndarray:
    # Each one as those around it on the line are.
    reach = min(round(_CALM / _CLOSE), len(ways))
    around = numpy.pad(ways, ((reach, reach), (0, 0)), "wrap" if closed else "edge")
    total = numpy.cumsum(numpy.concatenate((around[:1] * 0, around)), axis=0)
    return unit(total[2 * reach + 1 :] - total[: -2 * reach - 1])


def carried(
    cuts: Sequence[Cut], torn: Mesh, mended: Mesh, mirror: Plane | None, count: int
) -> list[Cut]:
    # count: how many quads all of it gets. Without the cuts that go through nothing.
    surface, found = Surface.of(*mended), {}
    quad = float(surface.areas.sum() / count) ** 0.5
    for chosen in _apart(cuts):
        divided = Divided.of(*torn, [cuts[number] for number in chosen], mirror, count)
        if divided is None:
            continue
        before = _Places.of({number: cuts[number].line for number in chosen}, divided, quad)
        new: dict[int, list[Cut]] = {}
        for line in _borders(surface, divided, before, quad):
            if mirror is None or _is_kept(line, mirror):
                number = before.most_beside(line)
                cut = replace(cuts[number], line=_led(line, cuts[number].line), behind=False)
                new.setdefault(number, []).append(cut)
        found = new | found
    return [cut for number in sorted(found) for cut in found[number]]


def _apart(cuts: Sequence[Cut]) -> Iterator[list[int]]:
    # The numbers of cuts that do not cross each other, so that every border goes all the way round.
    # Shreds that a stroke went through are only cut together: each time it is all of them but the
    # ones that cross one cut, and what those had to do with is left whole by the rest.
    crossed = [[at for at, other in enumerate(cuts) if _cross(cut, other)] for cut in cuts]
    left = sorted(range(len(cuts)), key=lambda number: -len(crossed[number]))
    while left:
        chosen = [number for number in range(len(cuts)) if number not in crossed[left[0]]]
        yield chosen
        left = [number for number in left if crossed[number] and number not in chosen]


def _cross(cut: Cut, other: Cut) -> bool:
    if cut is other:
        return False
    step = min(cut.line.length, other.line.length) / _STEPS
    places, others = resampled(cut.line, step).points, resampled(other.line, step).points
    return bool(point_tree(places).nearest(others)[1].min() < step)


def _borders(surface: Surface, divided: Divided, cuts: _Places, quad: float) -> list[Line]:
    # Where what is closest to one side of a cut meets what is closest to another one. A shred that
    # hangs over a cut was never cut, as that would have divided nothing: where it is from does not
    # matter.
    points, pairs = surface.points, surface.edges.pairs
    step = float(numpy.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1).mean())
    near = cuts.tree.nearest(points)[1] < _BESIDE * quad
    near = grown(near, pairs, round(_AROUND * quad / step))
    own = _spread(numpy.where(near, cuts.sections_at(points), -1), pairs)
    share = numpy.eye(len(divided.sections))[own]
    for _ in range(round(blur_rounds(_SHARED * quad, step))):
        share = (share + neighbour_mean(share, pairs)) / 2
    own = share[surface.triangles].sum(axis=1).argmax(axis=1)
    own = connected(len(divided.sections), _grown_together(surface, own, cuts, quad))[own]
    between = pairs[_sides(surface, own)[1]]
    rounds = round(blur_rounds(_SMOOTHED * quad, step))
    return [smoothed(line, rounds) for line in walked(points, between)]


def _spread(own: numpy.ndarray, pairs: numpy.ndarray) -> numpy.ndarray:
    # To every vertex with none, from the closest one that has a section.
    own = own.copy()
    both = numpy.concatenate((pairs, pairs[:, ::-1]))
    while len(onward := both[(own[both[:, 0]] >= 0) & (own[both[:, 1]] < 0)]):
        own[onward[:, 1]] = own[onward[:, 0]]
    return numpy.maximum(own, 0)


def _sides(surface: Surface, own: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The section on each side of every edge, one of each triangle, and where they are two.
    edges = surface.edges
    sides = numpy.sort(numpy.stack((own[edges.left], own[edges.right]), axis=1), axis=1)
    return sides, sides[:, 0] != sides[:, 1]


def _grown_together(
    surface: Surface, own: numpy.ndarray, cuts: _Places, quad: float
) -> list[tuple[int, int]]:
    # Sections that meet where no cut is: shreds that hung loose side by side.
    sides, apart = _sides(surface, own)
    kinds, kind = numpy.unique(sides[apart], axis=0, return_inverse=True)
    ends = surface.points[surface.edges.pairs[apart]]
    lengths = numpy.linalg.norm(ends[:, 0] - ends[:, 1], axis=1)
    away = cuts.tree.nearest(ends.mean(axis=1))[1]
    found = []
    for number, (one, other) in enumerate(kinds.tolist()):
        here = kind.reshape(-1) == number
        if away[here].mean() > max(_ALONG * lengths[here].sum(), quad):
            found.append((one, other))
    return found


def _led(line: Line, before: Line) -> Line:
    # The way the cut before ran, which tells what is to the left of it.
    beside = tangents(before)[point_tree(before.points).nearest(line.points)[0]]
    against = (tangents(line) * beside).sum() < 0
    return replace(line, points=line.points[::-1]) if against else line


def _is_kept(line: Line, mirror: Plane) -> bool:
    above = above_mirror(line.points, mirror)
    return bool(above.mean() >= 0 or above.min() < 0 < above.max())
