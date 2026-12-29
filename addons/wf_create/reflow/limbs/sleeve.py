# The quads of a limb as a sleeve between two borders, opened flat along a cut from one border to
# the other.
import heapq
import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy

from ...services.surface_topology import half_edges, halves
from ..native import nearest_index
from ..quad_mesh import QuadMesh, edges_of
from ..shape import Shape
from .chart import Chart, Jumps, field_over, measured
from .faces import Faces, Side
from .find import Limb
from .terrain import LevelLines, girth

# How much farther than the limb the sleeve is tried to reach, in quads, the widest first, and how
# far from the middle of the loops a quad may lie, as a share of the girth.
_MARGINS, _BESIDE = (2.0, 1.0, 0.0, -1.0, -2.0), 0.75
# A pocket that the levels left out is filled while it has fewer quads than this or than this share
# of the mesh.
_POCKET, _POCKET_SHARE, _POCKET_ROUNDS = 30, 0.02, 4
# How many level loops tell the girth along the sleeve, and how far from its borders, in quads.
_GIRTH_LEVELS, _GIRTH_MARGIN = 60, 0.3


@dataclass(frozen=True)
class Sleeve:
    chart: Chart
    quads: numpy.ndarray
    # Which quads and which vertices of the mesh these are.
    chosen: numpy.ndarray
    vertices: numpy.ndarray
    near: list[int]
    far: list[int]
    length: float
    # How long the loops round it are, in the measure of the points, and how far along.
    girths: numpy.ndarray
    girth_places: numpy.ndarray

    @cached_property
    def faces(self) -> Faces:
        return Faces(self.quads)

    @cached_property
    def middles_along(self) -> numpy.ndarray:
        return self.chart.along[self.quads].mean(axis=1)

    def between(self, first: Sequence[int], last: Sequence[int]) -> numpy.ndarray | None:
        # The quads between two closed rows of edges, or None when the rows meet.
        if set(first) & set(last):
            return None
        rows = (first, last)
        walls = {
            frozenset(side) for row in rows for side in zip(row, [*row[1:], row[0]], strict=True)
        }
        along = self.chart.along
        middle = (numpy.mean(along[list(first)]) + numpy.mean(along[list(last)])) / 2
        start = int(numpy.abs(self.middles_along - middle).argmin())
        inside, reached = {start}, [start]
        while reached:
            for side, other in self.faces.beside(reached.pop()):
                if frozenset(side) in walls:
                    continue
                if other is None:
                    return None
                if other not in inside:
                    inside.add(other)
                    reached.append(other)
        return numpy.array(sorted(inside))


def sleeve_of(shape: Shape, mesh: QuadMesh, faces: Faces, limb: Limb) -> Sleeve | None:
    quad = shape.quad
    found = _between_two_borders(mesh, faces, limb, quad / shape.size)
    if found is None:
        return None
    chosen, borders = found
    vertices, quads = numpy.unique(mesh.quads[chosen], return_inverse=True)
    quads, points = quads.reshape(-1, 4), mesh.points[vertices]
    near, far = (numpy.searchsorted(vertices, border).tolist() for border in borders)
    if limb.field[vertices[near]].mean() > limb.field[vertices[far]].mean():
        near, far = far, near
    triangles = halves(quads)
    values = numpy.r_[numpy.zeros(len(near)), numpy.ones(len(far))]
    field = field_over(points, triangles, numpy.array(near + far), values)
    lines = LevelLines(points, triangles)
    way = measured(lines, field, quad)
    if way is None:
        return None
    jumps = _jumps(triangles, _cut(points, triangles, near, far))
    turn = field_over(points, triangles, numpy.array([0]), numpy.zeros(1), jumps)
    length = way.steps[-1]
    levels = numpy.linspace(_GIRTH_MARGIN, length - _GIRTH_MARGIN, _GIRTH_LEVELS)
    loops = [lines.at(way.along, level) for level in levels]
    if not all(loops):
        return None
    girths = numpy.array([max(map(girth, level)) for level in loops])
    chart = Chart(points, triangles, way.along, turn, jumps)
    return Sleeve(chart, quads, chosen, vertices, near, far, length, girths, levels)


def _between_two_borders(
    mesh: QuadMesh, faces: Faces, limb: Limb, step: float
) -> tuple[numpy.ndarray, list[list[int]]] | None:
    # step: about how much the field, which goes from 0 to 1 over the shape, rises in a quad.
    level = limb.field[mesh.quads].mean(axis=1)
    middles = mesh.points[mesh.quads].mean(axis=1)
    for margin in _MARGINS:
        above = level > limb.first_level - margin * step
        chosen = numpy.flatnonzero(above & (level < limb.last_level + margin * step))
        beside = limb.middles[nearest_index(limb.middles, middles[chosen])]
        away = numpy.linalg.norm(beside - middles[chosen], axis=1)
        chosen = chosen[away < _BESIDE * limb.girth]
        if not len(chosen):
            continue
        chosen = numpy.array(faces.connected(chosen.tolist())[0])
        chosen = _with_pockets(mesh, faces, limb, chosen)
        borders = _borders(mesh.quads[chosen])
        if borders is not None and len(borders) == 2:
            return chosen, borders
    return None


def _with_pockets(mesh: QuadMesh, faces: Faces, limb: Limb, chosen: numpy.ndarray) -> numpy.ndarray:
    # Whatever is not joined to a large rest belongs to the limb.
    everything = numpy.arange(len(mesh.quads))
    small = max(_POCKET, _POCKET_SHARE * len(mesh.quads))
    for _ in range(_POCKET_ROUNDS):
        rest = faces.connected(numpy.setdiff1d(everything, chosen).tolist())
        pockets = [
            part
            for part in rest
            if len(part) < small and limb.field[mesh.quads[part]].mean() > limb.first_level
        ]
        if not pockets:
            break
        chosen = numpy.concatenate((chosen, *pockets))
    return chosen


def _borders(quads: numpy.ndarray) -> list[list[int]] | None:
    # The closed walks along the open sides, or None where one touches another.
    sides = set(map(tuple, half_edges(quads).tolist()))
    open_sides = [(start, end) for start, end in sides if (end, start) not in sides]
    following = dict(open_sides)
    if len(following) != len(open_sides):
        return None
    walks = []
    while following:
        start, after = following.popitem()
        walk = [start]
        while after != start and after in following:
            walk.append(after)
            after = following.pop(after)
        walks.append(walk)
    return walks


def _cut(
    points: numpy.ndarray, triangles: numpy.ndarray, near: list[int], far: list[int]
) -> list[int]:
    # The shortest way along edges from the far border to the near one.
    beside: dict[int, list[int]] = {}
    for start, end in edges_of(triangles).tolist():
        beside.setdefault(start, []).append(end)
        beside.setdefault(end, []).append(start)
    waiting, came, goal = [(0.0, start, -1) for start in near], {}, set(far)
    heapq.heapify(waiting)
    while waiting:
        so_far, place, before = heapq.heappop(waiting)
        if place in came:
            continue
        came[place] = before
        if place in goal:
            break
        for other in beside[place]:
            if other not in came:
                step = numpy.linalg.norm(points[place] - points[other])
                heapq.heappush(waiting, (so_far + step, other, place))
    path = [place]
    while came[path[-1]] >= 0:
        path.append(came[path[-1]])
    return path


def _jumps(triangles: numpy.ndarray, path: list[int]) -> Jumps:
    # The edges that leave the path to its left carry one whole turn.
    rows = triangles.tolist()
    left_of = {side: number for number, row in enumerate(rows) for side in _around(row)}
    on_path = set(path)
    beside = {left_of[side] for side in itertools.pairwise(path)}
    grown = True
    while grown:
        # Fans on the left go on through edges with one end on the path, never across it.
        grown = False
        for number in list(beside):
            for start, end in _around(rows[number]):
                if (start in on_path) == (end in on_path):
                    continue
                other = left_of.get((end, start))
                if other is not None and other not in beside:
                    beside.add(other)
                    grown = True
    jumps = {}
    for number in beside:
        for start, end in _around(rows[number]):
            if (start in on_path) != (end in on_path):
                leaving = (start, end) if start in on_path else (end, start)
                jumps[leaving], jumps[leaving[::-1]] = 1, -1
    return jumps


def _around(row: Sequence[int]) -> list[Side]:
    return list(zip(row, (*row[1:], row[0]), strict=True))
