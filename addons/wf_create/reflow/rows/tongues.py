# A tongue: a closed end that stands out of a mesh. It gets level rings all the way and a small grid
# at its end, in place of rows that cross it aslant.
import heapq
from dataclasses import dataclass
from itertools import pairwise

import numpy

from ...services.polylines import lengths_along, placed, point_tree
from ...services.surface_topology import halves, neighbour_lists
from ..native import NearestPlaces
from ..quad_mesh import QuadMesh, edges_of, torn_edges
from ..shape import Shape
from .discs import Disc, DiscLimits, discs

_TONGUES = DiscLimits(
    rounds=12, most_quads=250, longest_rim=26, fewest_in_rim=6, most_in_rim=18, surplus=1.7
)
# In quads.
_SHORTEST = 1.5
_BESIDE_THE_RIM = 0.35
_LEVEL_STEP = 0.25
_FEWEST_LEVELS = 4
_SMOOTHING = 25


def with_level_tongue(
    mesh: QuadMesh, inside: numpy.ndarray, shape: Shape, quad: float
) -> QuadMesh | None:
    # The first tongue, of those with the most to win, that can be laid. None when there is none.
    found = discs(mesh, inside, quad, _TONGUES)
    if not found:
        return None
    middles = shape.points[shape.triangles].mean(axis=1)
    nearest = NearestPlaces(mesh.points, halves(mesh.quads))
    for tongue in found:
        under = _under(mesh, tongue, nearest, middles, quad)
        laid = _laid(mesh, tongue, shape, shape.triangles[under], quad)
        if laid is not None:
            return laid
    return None


def _under(
    mesh: QuadMesh,
    tongue: Disc,
    nearest: NearestPlaces,
    middles: numpy.ndarray,
    quad: float,
) -> numpy.ndarray:
    # The triangles of the shape that lie under the tongue.
    corners = mesh.points[mesh.quads[tongue.quads]].reshape(-1, 3)
    low, high = corners.min(axis=0) - 2 * quad, corners.max(axis=0) + 2 * quad
    near = numpy.flatnonzero(((middles > low) & (middles < high)).all(axis=1))
    quads = nearest(middles[near])[2] % len(mesh.quads)
    return near[numpy.isin(quads, tongue.quads)]


@dataclass(frozen=True)
class _Heights:
    # How far each vertex of a surface is from the rim of the tongue, along the surface.
    points: numpy.ndarray
    triangles: numpy.ndarray
    values: numpy.ndarray

    def level(self, height: float) -> numpy.ndarray | None:
        # The longest closed line of this height.
        above = self.values > height
        ends = numpy.roll(self.triangles, -1, axis=1)
        crossed = above[self.triangles] != above[ends]
        sides = numpy.stack((self.triangles, ends), axis=2)[crossed]
        beside: dict[tuple[int, int], list[tuple[int, int]]] = {}
        names = [tuple(sorted(side)) for side in sides.tolist()]
        for one, other in zip(names[::2], names[1::2], strict=True):
            beside.setdefault(one, []).append(other)
            beside.setdefault(other, []).append(one)
        lines = [self._place(line, height) for line in _closed_lines(beside)]
        return max(lines, key=_length, default=None)

    def _place(self, line: list[tuple[int, int]], height: float) -> numpy.ndarray:
        one, other = numpy.array(line).T
        share = (height - self.values[one]) / (self.values[other] - self.values[one])
        return self.points[one] * (1 - share)[:, None] + self.points[other] * share[:, None]


def _closed_lines(
    beside: dict[tuple[int, int], list[tuple[int, int]]],
) -> list[list[tuple[int, int]]]:
    fewest, lines, seen = 6, [], set()
    for start in beside:
        if start in seen:
            continue
        line = [start]
        seen.add(start)
        while following := [side for side in beside[line[-1]] if side not in seen]:
            line.append(following[0])
            seen.add(following[0])
        if len(line) >= fewest and start in beside[line[-1]]:
            lines.append(line)
    return lines


def _length(line: numpy.ndarray) -> float:
    return float(numpy.linalg.norm(numpy.roll(line, -1, axis=0) - line, axis=1).sum())


def _heights(shape: Shape, triangles: numpy.ndarray, rim: numpy.ndarray, quad: float) -> _Heights:
    used, own = numpy.unique(triangles, return_inverse=True)
    points, own = shape.points[used], own.reshape(-1, 3)
    shares = numpy.linspace(0, 1, 12, endpoint=False)[:, None, None]
    along = (rim * (1 - shares) + numpy.roll(rim, -1, axis=0) * shares).reshape(-1, 3)
    straight = point_tree(along).nearest(points)[1]
    at_rim = straight < _BESIDE_THE_RIM * quad
    edges = edges_of(own)
    values = _walked(points, edges, numpy.where(at_rim, straight, numpy.inf))
    reached = numpy.isfinite(values)
    first, second = edges.T
    count = len(points)
    degree = numpy.maximum(numpy.bincount(edges.ravel(), minlength=count), 1)
    for _ in range(_SMOOTHING):
        known = numpy.where(reached, values, 0)
        around = numpy.bincount(first, known[second], count)
        around += numpy.bincount(second, known[first], count)
        smooth = 0.5 * values + 0.5 * around / degree
        values = numpy.where(reached & ~at_rim, smooth, values)
    return _Heights(points, own[reached[own].all(axis=1)], values)


def _walked(points: numpy.ndarray, edges: numpy.ndarray, start: numpy.ndarray) -> numpy.ndarray:
    beside = neighbour_lists(len(points), edges)
    values, places = start.tolist(), points
    waiting = [(value, vertex) for vertex, value in enumerate(values) if value < numpy.inf]
    heapq.heapify(waiting)
    while waiting:
        value, vertex = heapq.heappop(waiting)
        if value > values[vertex] or not beside[vertex]:
            continue
        ways = numpy.linalg.norm(places[beside[vertex]] - places[vertex], axis=1)
        for other, way in zip(beside[vertex], ways.tolist(), strict=True):
            if value + way < values[other]:
                values[other] = value + way
                heapq.heappush(waiting, (values[other], other))
    return numpy.array(values)


def _laid(
    mesh: QuadMesh, tongue: Disc, shape: Shape, triangles: numpy.ndarray, quad: float
) -> QuadMesh | None:
    if not len(triangles):
        return None
    rim, count = mesh.points[tongue.rim], len(tongue.rim)
    heights = _heights(shape, triangles, rim, quad)
    if not len(heights.triangles):
        return None
    top = float(heights.values[numpy.isfinite(heights.values)].max())
    last = _last_whole_level(heights, top, quad)
    if last is None:
        return None
    thick = max(1, round(count / 8))
    # What is left above the last ring is covered by a grid: its short half on each side.
    stop = min(top - max(0.8, 0.5 * thick) * quad, last)
    rings = _rings(heights, rim, stop, max(1, round(stop / quad)), shape.nearest)
    if rings is None:
        return None
    first = len(mesh.points)
    names = [numpy.array(tongue.rim)]
    names += [first + count * at + numpy.arange(count) for at in range(len(rings))]
    points = [mesh.points, *rings]
    quads = [numpy.delete(mesh.quads, tongue.quads, axis=0)]
    for below, above in pairwise(names):
        sides = below, numpy.roll(below, -1), numpy.roll(above, -1), above
        quads.append(numpy.stack(sides, axis=1))
    end, inside = _end_grid(rings[-1], thick, shape.nearest)
    all_names = numpy.concatenate((names[-1], names[-1][-1] + 1 + numpy.arange(len(inside))))
    quads.append(all_names[end])
    laid = QuadMesh(numpy.concatenate((*points, inside)), numpy.concatenate(quads))
    return laid if torn_edges(laid) <= torn_edges(mesh) else None


def _last_whole_level(heights: _Heights, top: float, quad: float) -> float | None:
    if top < _SHORTEST * quad:
        return None
    levels = numpy.arange(1, int(top / (_LEVEL_STEP * quad))) * _LEVEL_STEP * quad
    whole = 0
    for level in levels.tolist():
        if heights.level(level) is not None:
            whole += 1
        elif whole or level >= 1.6 * quad:
            return level if whole >= _FEWEST_LEVELS else None
    return float(levels[-1]) if whole >= _FEWEST_LEVELS else None


def _rings(
    heights: _Heights, rim: numpy.ndarray, stop: float, count: int, nearest: NearestPlaces
) -> list[numpy.ndarray] | None:
    # Rings at even heights. A level too close to the rim to be whole lies between the ring below
    # and the next whole one.
    levels = [heights.level(stop * at / count) for at in range(1, count + 1)]
    if levels[-1] is None:
        return None
    rings, before, skipped = [], rim, 0
    for level in levels:
        if level is None:
            skipped += 1
            continue
        ring = _as_before(level, before)
        for at in range(1, skipped + 1):
            share = at / (skipped + 1)
            rings.append(nearest(before * (1 - share) + ring * share)[0])
        rings.append(ring)
        before, skipped = ring, 0
    return rings


def _as_before(line: numpy.ndarray, before: numpy.ndarray) -> numpy.ndarray:
    # As many even places along the closed line as the ring before has, that start and turn as it.
    count, wanted = len(before), before - before.mean(axis=0)
    least, best = numpy.inf, None
    for way in (line, line[::-1]):
        closed = numpy.concatenate((way, way[:1]))
        lengths = lengths_along(closed)
        for turn in numpy.linspace(0, 1, 4 * count, endpoint=False):
            at = ((numpy.arange(count) / count + turn) % 1) * lengths[-1]
            places = placed(at, lengths, closed)
            cost = ((places - places.mean(axis=0) - wanted) ** 2).sum()
            if cost < least:
                least, best = cost, places
    return best


def _end_grid(
    ring: numpy.ndarray, thick: int, nearest: NearestPlaces
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # A grid as thick as the end is, over the last ring: where its two long sides are nearest to
    # each other. The names are places in the ring, then the vertices inside.
    count = len(ring)
    wide = count // 2 - thick
    order = numpy.arange(count)
    side, facing = order[: wide + 1], thick + 2 * wide - order[: wide + 1]
    apart = [
        numpy.linalg.norm(
            ring[(turn + side) % count] - ring[(turn + facing) % count], axis=1
        ).mean()
        for turn in range(count)
    ]
    way = (int(numpy.argmin(apart)) + numpy.arange(count + 1)) % count
    names = numpy.empty((thick + 1, wide + 1), dtype=numpy.int64)
    names[0], names[:, -1] = way[: wide + 1], way[wide : wide + thick + 1]
    names[-1, ::-1] = way[wide + thick : 2 * wide + thick + 1]
    names[::-1, 0] = way[2 * wide + thick :]
    within = thick - 1, wide - 1
    names[1:-1, 1:-1] = count + numpy.arange(within[0] * within[1]).reshape(within)
    share = (numpy.arange(1, thick) / thick)[:, None, None]
    inside = ring[names[0, 1:-1]][None] * (1 - share) + ring[names[-1, 1:-1]][None] * share
    inside = inside.reshape(-1, 3)
    corners = names[:-1, :-1], names[:-1, 1:], names[1:, 1:], names[1:, :-1]
    quads = numpy.stack(corners, axis=-1).reshape(-1, 4)
    return quads, nearest(inside)[0] if len(inside) else inside
