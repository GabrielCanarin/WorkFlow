# A tube of the body, from its first closed ring to its last, laid again as level rings: where the
# count differs at both ends the columns to spare end in one place, on the side that is hidden most.
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Self

import numpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from ...services.polylines import lengths_along, placed
from ...services.surface_fit import folded_vertices
from ...services.surface_topology import grown
from ..quad_mesh import QuadMesh, edges_of
from ..vectors import soft_unit
from .centre_line import carried, evenly_spaced, sideways, smoothed, ways_ahead
from .lay import faults_of
from .patched import patched
from .profiles import Part
from .ring_net import Ending, RingNet, apart, ring_net
from .sheet import Sheet
from .tube_runs import TubeRun, tube_runs

_MOST_RUNS = 12
# In quads, how far a vertex of the old tube may be from the new one: farther away it was part of
# something that stands on the tube, a knob or an eye.
_LOST = 0.75
# In quads from ring to ring.
_RING = 1.35
# The middle of the tube is read at so many levels, each time from so many parts of the circle, and
# smoothed over so many of its places, first all of it and then again between its ends.
_LEVELS, _PARTS, _CENTRED = 120, 12, 10
_STEP, _SMOOTH, _SMOOTH_AGAIN = 0.25, 8.0, 4.0
# How much a vertex goes by those on the next ring.
_ALONG = 2.5
# Where columns end: so many rings from both ends at least, the ways out that are tried, from how
# far out, in radii, and in quads how far the view goes and what a place far from the middle costs.
_FROM_END, _WAYS, _OUT, _VIEW, _OFF_MIDDLE = 3, 24, 1.7, 40.0, 2.0
# Over how many rings an end that is aslant fades out.
_ASLANT = 2.0
# In radii, where the wall is looked for on the way out from the middle, how many walls are passed
# on the way, and the least cosine between that way and the one the wall looks.
_NEAREST, _FARTHEST, _MOST_WALLS, _FACING = 0.5, 1.8, 6, 0.2
# How far a radius may be from the usual one of its ring and those beside it.
_USUAL, _BESIDE = (0.6, 1.5), 1.5
_FILLED, _UNFOLDED = 100, 30


def with_even_tubes(part: Part, mesh: QuadMesh) -> QuadMesh:
    faults, tried, barred = faults_of(mesh), set(), set()
    for _ in range(_MOST_RUNS):
        sheet = Sheet(mesh)
        skin = _skin(mesh)
        for run in tube_runs(sheet, part.quad, barred):
            ends = tuple(_middle(mesh.points[ring]) for ring in (run.first, run.last))
            if ends in tried:
                continue
            tried.add(ends)
            after = _laid(part, sheet, run, skin)
            if after is None or faults_of(after) > faults:
                continue
            lost = _lost(mesh, run, after, _LOST * part.quad)
            barred |= lost
            # The run ends before what would be lost.
            mesh = mesh if lost else after
            break
        else:
            break
    return mesh


def _skin(mesh: QuadMesh) -> BVHTree:
    return BVHTree.FromPolygons(mesh.points.tolist(), mesh.quads.tolist())


def _middle(places: numpy.ndarray) -> tuple[float, ...]:
    return tuple(places.mean(axis=0).round(3).tolist())


def _lost(mesh: QuadMesh, run: TubeRun, after: QuadMesh, far: float) -> set[tuple[float, ...]]:
    skin = _skin(after)
    places = mesh.points[numpy.unique(mesh.quads[run.quads])].tolist()
    return {tuple(place) for place in places if skin.find_nearest(Vector(place))[3] > far}


@dataclass(frozen=True)
class _Axis:
    # The line along the middle of a tube, and two ways across at each of its places.
    points: numpy.ndarray
    ways: numpy.ndarray
    first: numpy.ndarray
    second: numpy.ndarray
    lengths: numpy.ndarray

    @classmethod
    def along(cls, points: numpy.ndarray) -> Self:
        ways = ways_ahead(points)
        first = carried(ways, sideways(ways[0]))
        return cls(points, ways, first, numpy.cross(ways, first), lengths_along(points))

    def turns(self, places: numpy.ndarray, at: int) -> numpy.ndarray:
        # Of a ring round one place of the line, as shares of the circle that go on from each other.
        out = places - self.points[at]
        turns = numpy.arctan2(out @ self.second[at], out @ self.first[at])
        return numpy.unwrap(turns) / 2 / numpy.pi


@dataclass(frozen=True)
class _End:
    # A ring at an end of the tube, the way the angle grows.
    vertices: list[int]
    turns: numpy.ndarray
    # How far along the line each vertex lies from the end.
    ahead: numpy.ndarray

    @classmethod
    def of(cls, points: numpy.ndarray, ring: list[int], axis: _Axis, at: int) -> Self:
        turns = axis.turns(points[ring], at)
        if turns[-1] < turns[0]:
            ring, turns = ring[::-1], turns[::-1]
        return cls(ring, turns, (points[ring] - axis.points[at]) @ axis.ways[at])

    def rolled(self, by: int) -> Self:
        return type(self)(
            self.vertices[by:] + self.vertices[:by],
            numpy.roll(self.turns, -by),
            numpy.roll(self.ahead, -by),
        )

    def ahead_at(self, turns: numpy.ndarray) -> numpy.ndarray:
        order = numpy.argsort(self.turns % 1)
        return numpy.interp(turns % 1, (self.turns % 1)[order], self.ahead[order], period=1)


def _laid(part: Part, sheet: Sheet, run: TubeRun, skin: BVHTree) -> QuadMesh | None:
    points, quad = sheet.mesh.points, part.quad
    axis = _Axis.along(_centre_line(sheet.mesh, run, quad))
    first, last = _End.of(points, run.first, axis, 0), _End.of(points, run.last, axis, -1)
    radius = numpy.linalg.norm(points[first.vertices] - axis.points[0], axis=1).mean()
    rings = max(1, round(axis.lengths[-1] / (_RING * quad)))
    endings = []
    if pairs := (len(run.first) - len(run.last)) // 2:
        hidden = _hidden_place(_View(axis, skin, radius, quad), rings, pairs)
        if hidden is None:
            return None
        endings = [Ending(hidden[0], (hidden[1] - first.turns[0]) % 1, pairs)]
    net = ring_net(len(run.first), rings, endings)
    if net is None:
        return None
    last = _rolled_to(last, net.turns[net.last] + first.turns[0])
    tube = _RoundTube(part, axis, _turned_between(net, first, last), (first, last), radius)
    laid = tube.points(points)
    count = len(first.vertices)
    numbers = len(points) + numpy.arange(len(laid))
    numbers[:count], numbers[net.last] = first.vertices, last.vertices
    after = patched(sheet, run.quads, numpy.concatenate((points, laid)), numbers[net.quads])
    return after and after.mesh


def _centre_line(mesh: QuadMesh, run: TubeRun, quad: float) -> numpy.ndarray:
    vertices, quads = numpy.unique(mesh.quads[run.quads], return_inverse=True)
    points, pairs = mesh.points[vertices], edges_of(quads.reshape(-1, 4))
    ends = [numpy.searchsorted(vertices, ring) for ring in (run.first, run.last)]
    levels = _levels(points, pairs, *ends)
    middles = [points[ends[0]].mean(axis=0)]
    for level in numpy.linspace(0, 1, _LEVELS)[1:-1]:
        start, end = pairs[(levels[pairs[:, 0]] > level) != (levels[pairs[:, 1]] > level)].T
        share = (level - levels[start]) / (levels[end] - levels[start])
        middles.append(_middle_of(points[start] + share[:, None] * (points[end] - points[start])))
    middles = numpy.array([*middles, points[ends[1]].mean(axis=0)])
    line = smoothed(evenly_spaced(middles, _STEP * quad), _SMOOTH)
    line[0], line[-1] = middles[0], middles[-1]
    inner = smoothed(line, _SMOOTH_AGAIN)[1:-1]
    return numpy.concatenate((line[:1], inner, line[-1:]))


def _levels(
    points: numpy.ndarray, pairs: numpy.ndarray, first: numpy.ndarray, last: numpy.ndarray
) -> numpy.ndarray:
    # A height for each vertex that rises evenly from the first ring to the last.
    count, (start, end) = len(points), pairs.T
    weights = 1 / numpy.linalg.norm(points[start] - points[end], axis=1)
    pull = numpy.zeros((count, count))
    pull[start, end] = pull[end, start] = -weights
    pull[numpy.arange(count), numpy.arange(count)] = numpy.bincount(
        pairs.ravel(), numpy.repeat(weights, 2), count
    )
    levels = numpy.zeros(count)
    levels[last] = 1
    free = numpy.ones(count, dtype=bool)
    free[first] = free[last] = False
    levels[free] = numpy.linalg.solve(
        pull[numpy.ix_(free, free)], -pull[numpy.ix_(free, last)].sum(axis=1)
    )
    return levels


def _middle_of(places: numpy.ndarray) -> numpy.ndarray:
    # Of a loop, however many places each side of it has.
    middle = places.mean(axis=0)
    for _ in range(_CENTRED):
        out = places - middle
        sides = numpy.linalg.eigh(out.T @ out)[1]
        turns = numpy.arctan2(out @ sides[:, 1], out @ sides[:, 2])
        parts = ((turns + numpy.pi) / 2 / numpy.pi * _PARTS).astype(int) % _PARTS
        middle = numpy.mean([places[parts == part].mean(axis=0) for part in numpy.unique(parts)], 0)
    return middle


@dataclass(frozen=True)
class _View:
    axis: _Axis
    skin: BVHTree
    radius: float
    quad: float

    def open_way(self, place: int, turn: float) -> float:
        # How far it is from the tube to what hides it there.
        axis, angle = self.axis, 2 * numpy.pi * turn
        way = numpy.cos(angle) * axis.first[place] + numpy.sin(angle) * axis.second[place]
        start = axis.points[place] + way * self.radius * _OUT
        far = _VIEW * self.quad
        place, _, _, away = self.skin.ray_cast(Vector(start), Vector(way), far)
        return far if place is None else away


def _hidden_place(view: _View, rings: int, pairs: int) -> tuple[int, float] | None:
    # The ring and the turn.
    lengths, best, least = view.axis.lengths, None, numpy.inf
    for ring in range(_FROM_END, rings - _FROM_END - pairs):
        place = numpy.interp(ring * lengths[-1] / rings, lengths, numpy.arange(len(lengths)))
        off = _OFF_MIDDLE * view.quad * abs(ring - rings / 2) / rings
        for turn in (numpy.arange(_WAYS) / _WAYS).tolist():
            seen = view.open_way(int(place.round()), turn) + off
            if seen < least:
                best, least = (ring, turn), seen
    return best


def _rolled_to(end: _End, turns: numpy.ndarray) -> _End:
    # From the vertex on that fits the first of these turns best.
    off = [(apart(numpy.roll(end.turns, -by), turns) ** 2).sum() for by in range(len(end.vertices))]
    return end.rolled(int(numpy.argmin(off)))


def _turned_between(net: RingNet, first: _End, last: _End) -> RingNet:
    # The turns counted from the first vertex of the first ring.
    start = first.turns[0]
    count, turns = len(first.vertices), net.turns.copy()
    turns[:count], turns[net.last] = first.turns - start, last.turns - start
    held = numpy.arange(len(turns)) < count
    held[net.last] = True
    return RingNet(net.quads, net.rings, turns, net.in_block, net.last).evened(held, _ALONG)


@dataclass(frozen=True)
class _RoundTube:
    part: Part
    axis: _Axis
    net: RingNet
    ends: Sequence[_End]
    radius: float

    def points(self, before: numpy.ndarray) -> numpy.ndarray:
        # before: of the mesh.
        axis, net, (first, last) = self.axis, self.net, self.ends
        turns, rings = net.turns + first.turns[0], net.rings
        count = rings[net.last[0]]
        lengths = rings / count * axis.lengths[-1]
        lengths = lengths + first.ahead_at(turns) * numpy.exp(-((rings / _ASLANT) ** 2))
        lengths += last.ahead_at(turns) * numpy.exp(-(((count - rings) / _ASLANT) ** 2))
        numbers = numpy.arange(len(axis.points))
        at = numpy.interp(lengths, axis.lengths, numbers)
        middles, over, beside = (
            placed(at, numbers, values) for values in (axis.points, axis.first, axis.second)
        )
        angles = 2 * numpy.pi * turns
        ways = numpy.cos(angles)[:, None] * soft_unit(over) + numpy.sin(angles)[
            :, None
        ] * soft_unit(beside)
        radii = self._evened(self._radii(middles, ways))
        held = numpy.zeros(len(radii), dtype=bool)
        for end, ring in ((first, numpy.arange(len(first.vertices))), (last, net.last)):
            radii[ring] = numpy.linalg.norm(before[end.vertices] - middles[ring], axis=1)
            held[ring] = True
        return self._unfolded(middles, ways, radii, held)

    def _radii(self, middles: numpy.ndarray, ways: numpy.ndarray) -> numpy.ndarray:
        # How far out the wall is that looks the same way; nan where there is none.
        walls, facing = self.part.walls, self.part.facets.normals
        radii = numpy.full(len(middles), numpy.nan)
        for number, (middle, way) in enumerate(zip(middles, ways, strict=True)):
            start, ahead, away = Vector(middle), Vector(way), 0.0
            for _ in range(_MOST_WALLS):
                left = _FARTHEST * self.radius - away
                place, _, wall, further = walls.ray_cast(start + ahead * away, ahead, left)
                if place is None:
                    break
                away += further + 1e-6
                if facing[wall] @ way > _FACING and away > _NEAREST * self.radius:
                    radii[number] = away
                    break
        return radii

    def _evened(self, radii: numpy.ndarray) -> numpy.ndarray:
        # Where no wall was met, or one far from the usual, the way of the neighbours is taken.
        rings = self.net.rings
        usual = numpy.empty(len(radii))
        for ring in numpy.unique(rings):
            usual[rings == ring] = numpy.nanmedian(radii[numpy.abs(rings - ring) < _BESIDE])
        lowest, highest = _USUAL
        missing = numpy.isnan(radii) | (radii > highest * usual) | (radii < lowest * usual)
        radii = numpy.where(missing, usual, radii)
        for _ in range(_FILLED if missing.any() else 0):
            radii[missing] = self._beside(radii)[missing]
        return radii

    def _beside(self, radii: numpy.ndarray) -> numpy.ndarray:
        # The mean of the radii beside each one.
        (start, end), count = self._pairs.T, len(radii)
        total = numpy.bincount(start, radii[end], count) + numpy.bincount(end, radii[start], count)
        return total / numpy.bincount(self._pairs.ravel(), minlength=count)

    @cached_property
    def _pairs(self) -> numpy.ndarray:
        return edges_of(self.net.quads)

    def _unfolded(
        self,
        middles: numpy.ndarray,
        ways: numpy.ndarray,
        radii: numpy.ndarray,
        held: numpy.ndarray,
    ) -> numpy.ndarray:
        # A place that folds is eased along the tube with what lies round it.
        for _ in range(_UNFOLDED):
            points = middles + radii[:, None] * ways
            folded = numpy.array(folded_vertices(points, self.net.quads), dtype=bool)
            if not folded.any():
                break
            folded = grown(folded, self._pairs, 2) & ~held
            radii = numpy.where(folded, 0.5 * radii + 0.5 * self._beside(radii), radii)
        return points
