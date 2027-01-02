# Something long and thin that was cut off, like a bar, a strap or the end of a cord: rings of quads
# from one cut to the other, or to its tip.
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Self

import bpy
import numpy

from ...services.polylines import Line, length_of, lengths_along, placed, resampled, walked
from ...services.surface_fit import folded_vertices
from ...services.surface_gaps import border_loops
from ...services.surface_prep import reduced
from ...services.surface_ribbon import passed
from ...services.surface_split import Sides
from ...services.surface_topology import (
    Walls,
    counted_edges,
    face_normals,
    halves,
    triangle_tree,
    unit,
)
from ..quad_mesh import QuadMesh
from ..tubes.blocks import capped, quads_between
from .bands import facing_outwards
from .chart import pull_of

# In quads: how far it is around something thin. A piece with a tip is this many times
# longer than that, at least, or it is no more than a cap.
_AROUND, _LONG = 9.0, 0.5
# The fewest quads around it.
_FEWEST = 4
# So many triangles are enough to find the rings on. So many rings are looked at, with so many
# places on each, and the corners of the first one are tried in so many ways.
_TRIANGLES, _RINGS, _PLACES, _TURNS = 1_500, 80, 240, 12
# As a share of what it is around the middle: the last ring before a tip.
_LAST = 0.75
# In quads: how far the surface may be from the rings.
_BESIDE = 0.6


def rod_in(
    points: numpy.ndarray, triangles: numpy.ndarray, lines: Sequence[Line], quad: float
) -> QuadMesh | None:
    # lines: the cuts around the piece. None where it is anything else.
    thin = all(line.closed and line.length < _AROUND * quad for line in lines)
    if not thin or not 0 < len(lines) <= 2 or _openings(triangles) != len(lines):
        return None
    rings = _Rings.on(*reduced(points, triangles, _TRIANGLES, bpy.data.scenes[0]))
    return None if rings is None else rings.laid(triangle_tree(points, triangles), quad)


def _openings(triangles: numpy.ndarray) -> int | None:
    # Of one piece with no handle. None for any other.
    edges = counted_edges(triangles)[0]
    openings = 2 - (len(numpy.unique(triangles)) - len(edges) + len(triangles))
    return openings if openings == len(border_loops(triangles)) else None


@dataclass(frozen=True)
class _Rings:
    # Around the piece one after the other, every one with as many places, from the first cut on:
    # rings[i, j] is beside rings[i + 1, j].
    rings: numpy.ndarray
    has_tip: bool

    @classmethod
    def on(cls, points: numpy.ndarray, triangles: numpy.ndarray) -> Self | None:
        used, triangles = numpy.unique(triangles, return_inverse=True)
        points, triangles = points[used].astype(numpy.float64), triangles.reshape(-1, 3)
        first, *other = border_loops(triangles)
        piece = _Piece(points, triangles, first, other[0] if other else None)
        level = piece.warmth()
        leaning = piece.rings(level, _evenly(points, triangles, level))
        if len(leaning) <= _FEWEST:
            return None
        # The heat leans to one side where the triangles are long and thin: now straight across.
        along = _along(points, _side_by_side(leaning).mean(axis=1), _around(leaning))
        return cls(_side_by_side(piece.rings(along, piece.across(along))), not other)

    @cached_property
    def around(self) -> numpy.ndarray:
        steps = numpy.roll(self.rings, -1, axis=1) - self.rings
        return numpy.linalg.norm(steps, axis=2).sum(axis=1)

    @cached_property
    def thick(self) -> float:
        return float(numpy.median(self.around))

    def laid(self, walls: Walls, quad: float) -> QuadMesh | None:
        rings = self.rings
        if self.has_tip:
            full = numpy.flatnonzero(self.around > _LAST * self.thick)
            rings = rings[: full[-1] + 1]
        lengths = lengths_along(rings.mean(axis=1))
        is_cap = self.has_tip and lengths[-1] < _LONG * self.thick
        if is_cap or self.thick > _AROUND * quad:
            return None
        columns = max(2 * round(self.thick / quad / 2), _FEWEST)
        rows = max(round(lengths[-1] / quad), 1)
        at = numpy.linspace(0, lengths[-1], rows + 1)
        places = placed(at, lengths, rings.reshape(len(rings), -1)).reshape(rows + 1, _PLACES, 3)
        every = _PLACES // columns
        starts = range(0, every, max(every // _TURNS, 1))
        start = min(starts, key=lambda first: _off(places, places[:, first::every]))
        mesh = facing_outwards(self._with_quads(places[:, start::every], walls), walls)
        return mesh if _is_good(mesh, rings, quad) else None

    def _with_quads(self, rings: numpy.ndarray, walls: Walls) -> QuadMesh:
        numbers = numpy.arange(rings.shape[0] * rings.shape[1]).reshape(rings.shape[:2])
        points, quads = rings.reshape(-1, 3), quads_between(numpy.c_[numbers, numbers[:, :1]])
        if not self.has_tip:
            return QuadMesh(points, quads)
        # The block over the last ring, turned to have the squarest corners.
        ahead = unit(numpy.diff(rings[-2:].mean(axis=1), axis=0))
        blocks = []
        for turn in range(rings.shape[1] // 2):
            around = numpy.roll(numbers[-1], turn)
            inside, over = capped(around, points[around], len(points))
            _, met, away = walls.cast(inside, numpy.repeat(ahead, len(inside), axis=0), self.thick)
            raised = inside + numpy.where(met, away, 0)[:, None] * ahead
            every = numpy.concatenate((points, raised))
            blocks.append((_slant(every[over]), every, over))
        _, points, over = min(blocks, key=lambda block: block[0])
        return QuadMesh(points, numpy.concatenate((quads, over[:, ::-1])))


@dataclass(frozen=True)
class _Piece:
    points: numpy.ndarray
    triangles: numpy.ndarray
    first: Sequence[int]
    last: Sequence[int] | None

    def warmth(self) -> numpy.ndarray:
        # By vertex how far it is from the first cut on, from 0 to 1, as heat goes through.
        last = self.last
        if last is None:
            away = self.points - self.points[self.first].mean(axis=0)
            last = [int(numpy.linalg.norm(away, axis=1).argmax())]
        level = numpy.zeros(len(self.points))
        level[last] = 1
        inside = numpy.setdiff1d(numpy.arange(len(level)), [*self.first, *last])
        pull = pull_of(self.points, self.triangles)
        system = numpy.diag(pull.sum(axis=1)) - pull
        level[inside] = numpy.linalg.solve(system[numpy.ix_(inside, inside)], pull[inside] @ level)
        return level

    def across(self, along: numpy.ndarray) -> numpy.ndarray:
        # Where the rings are. They fan out to a cut that is not straight across.
        low, high = along[self.first].min(), along[self.first].max()
        start, end = 2 * high - low, along.max()
        if self.last is not None:
            low, high = along[self.last].min(), along[self.last].max()
            end = 2 * low - high
        return numpy.linspace(start, end, _RINGS + 2)[1:-1]

    def rings(self, level: numpy.ndarray, heights: numpy.ndarray) -> list[numpy.ndarray]:
        # The way around the piece at each of these levels, between its two ends.
        points, sides = self.points, Sides.named(self.triangles, len(self.points))
        found = [points[[*self.first, self.first[0]]]]
        for height in heights.tolist():
            above = level > height
            crossed = above[sides.ends[:, 0]] != above[sides.ends[:, 1]]
            one, two = sides.ends[crossed].T
            share = (height - level[one]) / (level[two] - level[one])
            places = numpy.zeros((len(crossed), 3))
            places[crossed] = points[one] + share[:, None] * (points[two] - points[one])
            ring = walked(places, passed(sides, crossed))
            if len(ring) == 1 and ring[0].closed:
                found.append(ring[0].points)
        return found if self.last is None else [*found, points[[*self.last, self.last[0]]]]


def _evenly(points: numpy.ndarray, triangles: numpy.ndarray, level: numpy.ndarray) -> numpy.ndarray:
    # Levels with as much of the surface between each of them.
    middles = level[triangles].mean(axis=1)
    order = numpy.argsort(middles)
    below = numpy.cumsum(face_normals(points, triangles)[1][order])
    share = numpy.linspace(0, 1, _RINGS + 2)[1:-1]
    return numpy.interp(share * below[-1], below, middles[order])


def _around(rings: Sequence[numpy.ndarray]) -> float:
    return float(numpy.median([length_of(ring) for ring in rings]))


def _along(points: numpy.ndarray, middles: numpy.ndarray, thick: float) -> numpy.ndarray:
    # By point how far it is along the line through the middle of the rings.
    line = resampled(Line(middles), thick).points
    lengths, ways = lengths_along(line), numpy.diff(line, axis=0)
    steps = numpy.diff(lengths)
    from_start = points[:, None] - line[:-1]
    share = (from_start * ways).sum(axis=2) / steps**2
    low, high = numpy.zeros(len(ways)), numpy.ones(len(ways))
    low[0], high[-1] = -numpy.inf, numpy.inf
    share = numpy.clip(share, low, high)
    off = numpy.linalg.norm(from_start - share[..., None] * ways, axis=2)
    nearest = off.argmin(axis=1)
    return lengths[nearest] + share[numpy.arange(len(points)), nearest] * steps[nearest]


def _side_by_side(rings: Sequence[numpy.ndarray]) -> numpy.ndarray:
    # As many places on each, turned to be as close as they get to those on the ring before.
    found = []
    for ring in rings:
        lengths = lengths_along(ring)
        places = placed(lengths[-1] * numpy.arange(_PLACES) / _PLACES, lengths, ring)
        if found:
            before = found[-1] - found[-1].mean(axis=0)
            places = max(
                (_turned(before, way) for way in (places, places[::-1])), key=lambda each: each[0]
            )[1]
        found.append(places)
    return numpy.array(found)


def _turned(before: numpy.ndarray, places: numpy.ndarray) -> tuple[float, numpy.ndarray]:
    # Turned so that both are most alike, and how much they are.
    own = numpy.fft.rfft(places - places.mean(axis=0), axis=0)
    alike = numpy.fft.irfft(own * numpy.conj(numpy.fft.rfft(before, axis=0)), _PLACES, axis=0)
    total = alike.sum(axis=1)
    return float(total.max()), numpy.roll(places, -int(total.argmax()), axis=0)


def _off(places: numpy.ndarray, corners: numpy.ndarray) -> float:
    # How far the places of every ring are from straight lines between some of them.
    share = numpy.arange(_PLACES) / (_PLACES // corners.shape[1])
    share = (share - share.astype(int))[:, None]
    every = _PLACES // corners.shape[1]
    first = numpy.repeat(corners, every, axis=1)
    second = numpy.repeat(numpy.roll(corners, -1, axis=1), every, axis=1)
    start = int(numpy.linalg.norm(places[0] - corners[0, 0], axis=1).argmin())
    between = first * (1 - share) + second * share
    return float(((numpy.roll(places, -start, axis=1) - between) ** 2).sum())


def _slant(corners: numpy.ndarray) -> float:
    ahead, back = (unit(numpy.roll(corners, way, axis=1) - corners) for way in (-1, 1))
    return float(((ahead * back).sum(axis=2) ** 2).sum())


def _is_good(mesh: QuadMesh, places: numpy.ndarray, quad: float) -> bool:
    if folded_vertices(mesh.points, mesh.quads).any():
        return False
    skin = triangle_tree(mesh.points, halves(mesh.quads))
    return bool(skin.nearest(places.reshape(-1, 3))[3].max() < _BESIDE * quad)
