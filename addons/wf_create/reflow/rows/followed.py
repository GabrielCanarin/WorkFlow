# Which row of a mesh follows which guide: for each guide the way along the edges that stays nearest
# to it, runs as it does and turns off a row as seldom as it can.
from collections.abc import Iterable
from dataclasses import dataclass

import numpy

from ...services.polylines import Spots, point_tree
from ...services.surface_grid import Grid
from ..quad_mesh import QuadMesh
from ..shape import Shape
from .guide_places import GuidePlaces, spaced

# In quads.
_STEP = 0.12
_REACH = 0.95
_TWIN_REACH = 0.4
# Two ways that turn less than this from each other, as a cosine, are of the same row.
_SAME_ROW = 0.7
_SAME_WAY = 0.85
# How much of an edge's length it may lead along the guide: less runs across it, more jumps.
_LEAST_LED, _MOST_LED = 0.4, 2.5
# What a way pays, in quads, to leave its row, where that is easier, and to stop and begin again.
_TURN, _TURN_AT_IRREGULAR, _GAP = 2.2, 0.5, 1.0
# How many ways that stopped are looked at to go on from.
_LAST = 60


@dataclass(frozen=True)
class Followed:
    guides: list[GuidePlaces]
    # For each vertex on a guide, the numbers of its guides.
    on: dict[int, list[int]]
    # The two ends of every edge that lies on a guide.
    edges: numpy.ndarray


@dataclass(frozen=True)
class _Step:
    # One side of a quad that runs along a guide, and how far along it starts and ends.
    begin: float
    end: float
    side: int
    gain: float
    start: int
    stop: int


@dataclass(frozen=True)
class _Way:
    worth: float
    sides: list[int]


def followed(shape: Shape, mesh: QuadMesh, quad: float) -> Followed:
    grid = Grid.of(mesh.quads, len(mesh.points))
    guides = [spaced(line, _STEP * quad) for line in shape.guides if line.length > 0]
    vertices = point_tree(mesh.points)
    near = [_Near(guide, mesh.points, grid, vertices, quad) for guide in guides]
    along = _Along(grid)
    alone = [along.best(each.steps()) for each in near]
    # The guide that is followed best chooses first. No other may take the same row after it.
    order = sorted(range(len(guides)), key=lambda i: -alone[i].worth * quad / guides[i].length)
    on: dict[int, list[int]] = {}
    taken: dict[int, list[numpy.ndarray]] = {}
    edges = []
    for i in order:
        way = along.best(near[i].steps(taken))
        for side in way.sides:
            ends = int(grid.start[side]), int(grid.end[side])
            edges.append(ends)
            for vertex in ends:
                if i not in on.setdefault(vertex, []):
                    on[vertex].append(i)
                    taken.setdefault(vertex, []).append(near[i].way_at(vertex))
    return Followed(guides, on, numpy.array(edges, dtype=numpy.int64).reshape(-1, 2))


class _Near:
    # The sides of quads that lie near a guide and run along it.
    def __init__(
        self, guide: GuidePlaces, points: numpy.ndarray, grid: Grid, vertices: Spots, quad: float
    ) -> None:
        self._guide = guide
        hits = [vertices.find_range(place, _REACH * quad) for place in guide.points[::3]]
        self._vertices = numpy.unique([vertex for found in hits for _, vertex, _ in found])
        self._vertices = self._vertices.astype(numpy.int64)
        self._place = numpy.full(len(points), -1)
        away = numpy.zeros(len(points))
        for vertex in self._vertices.tolist():
            _, place, distance = guide.tree.find(points[vertex])
            self._place[vertex] = place
            away[vertex] = distance / quad
        near = self._place >= 0
        sides = numpy.flatnonzero(near[grid.start] & near[grid.end])
        self._steps = self._along_guide(sides, points, grid, away, quad)

    def _along_guide(
        self,
        sides: numpy.ndarray,
        points: numpy.ndarray,
        grid: Grid,
        away: numpy.ndarray,
        quad: float,
    ) -> list[_Step]:
        guide, length = self._guide, self._guide.length
        long = numpy.linalg.norm(points[grid.end[sides]] - points[grid.start[sides]], axis=1)
        # An edge without a length runs no way.
        sides, long = sides[long > 0], long[long > 0]
        start, end = grid.start[sides], grid.end[sides]
        begin, stop = guide.along[self._place[start]], guide.along[self._place[end]]
        led = stop - begin
        if guide.closed:
            led = (led + length / 2) % length - length / 2
        way = points[end] - points[start]
        runs = guide.ways[self._place[start]] + guide.ways[self._place[end]]
        straight = (way * runs).sum(axis=1) / long / 2
        off = away[start] * away[start] + away[end] * away[end]
        gain = led / quad * (1 - 0.9 * off - 2.5 * (1 - straight))
        begin = begin % length if guide.closed else begin
        some = numpy.flatnonzero((led >= _LEAST_LED * long) & (led <= _MOST_LED * long))
        some = some[numpy.lexsort((sides[some], (begin + led)[some], begin[some]))]
        columns = begin, begin + led, sides, gain, start, end
        rows = zip(*(column[some].tolist() for column in columns), strict=True)
        return [_Step(*row) for row in rows]

    def way_at(self, vertex: int) -> numpy.ndarray:
        return self._guide.ways[self._place[vertex]]

    def steps(self, taken: dict[int, list[numpy.ndarray]] | None = None) -> Iterable[_Step]:
        # Without the vertices that another guide has taken for a row that runs the same way.
        barred = {
            vertex
            for vertex in (self._vertices.tolist() if taken else ())
            if any(abs(self.way_at(vertex) @ way) > _SAME_ROW for way in taken.get(vertex, ()))
        }
        return (
            step for step in self._steps if step.start not in barred and step.stop not in barred
        )


class _Along:
    def __init__(self, grid: Grid) -> None:
        self._on = grid.straight_on.tolist()
        self._regular = (grid.valence == 4).tolist()
        self._into: list[list[int]] = [[] for _ in self._regular]
        for side, vertex in enumerate(grid.end.tolist()):
            self._into[vertex].append(side)

    def best(self, steps: Iterable[_Step]) -> _Way:
        # Each step goes on from the best way that ends before it begins.
        worth: dict[int, float] = {}
        before: dict[int, int | None] = {}
        ends: dict[int, float] = {}
        rising: list[tuple[float, int]] = []
        for step in steps:
            most, last = self._way_into(step, worth, ends)
            for value, side in rising[-_LAST:]:
                if ends[side] <= step.begin and value - _GAP > most:
                    most, last = value - _GAP, side
            if step.gain + most <= 0:
                continue
            worth[step.side], before[step.side] = step.gain + most, last
            ends[step.side] = step.end
            if not rising or worth[step.side] > rising[-1][0]:
                rising.append((worth[step.side], step.side))
        if not worth:
            return _Way(0.0, [])
        side: int | None = max(worth, key=worth.__getitem__)
        value, sides = worth[side], []
        while side is not None:
            sides.append(side)
            side = before[side]
        return _Way(value, sides[::-1])

    def _way_into(
        self, step: _Step, worth: dict[int, float], ends: dict[int, float]
    ) -> tuple[float, int | None]:
        turn = _TURN if self._regular[step.start] else _TURN_AT_IRREGULAR
        most, last = 0.0, None
        for side in self._into[step.start]:
            if side in worth:
                value = worth[side] - (0 if self._on[side] == step.side else turn)
                if ends[side] <= step.begin + 1e-9 and value > most:
                    most, last = value, side
        return most, last


def on_both_sides(
    found: Followed, shape: Shape, mesh: QuadMesh, mates: numpy.ndarray, quad: float
) -> Followed:
    # A row that follows a guide on one side follows the twin of it on the other.
    guides = found.guides
    if shape.mirror is None or not guides:
        return found
    on = {vertex: list(numbers) for vertex, numbers in found.on.items()}
    places = point_tree(numpy.concatenate([guide.points for guide in guides]))
    ways = numpy.concatenate([guide.ways for guide in guides])
    owner = numpy.repeat(range(len(guides)), [len(guide.points) for guide in guides])
    for vertex in found.on:
        mate = int(mates[vertex])
        if mate < 0 or mate == vertex:
            continue
        for number in list(on[vertex]):
            place, at, _ = guides[number].tree.find(mesh.points[vertex])
            way = guides[number].ways[at] * [-1, 1, 1]
            twins = places.find_range(shape.mirrored(numpy.array(place)), _TWIN_REACH * quad)
            twin = next((i for _, i, _ in twins if abs(ways[i] @ way) > _SAME_WAY), None)
            if twin is None:
                continue
            there = [
                guides[i].ways[guides[i].tree.find(mesh.points[mate])[1]] for i in on.get(mate, ())
            ]
            taken = any(abs(other @ way) > _SAME_ROW for other in there)
            if not taken and owner[twin] not in on.setdefault(mate, []):
                on[mate].append(int(owner[twin]))
    return Followed(guides, on, found.edges)
