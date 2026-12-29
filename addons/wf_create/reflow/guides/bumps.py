# Closed lines round the soft bumps and hollows of a shape (a boss, a dent, a pad), where the
# surface bends back, on a fold or only softly. The middle of each comes from the difference of two
# evened shapes; the line round it is looked for over rays from there.
from collections.abc import Iterator
from dataclasses import dataclass

import numpy

from ...services.surface_topology import Walls, cross, triangle_tree
from ..native import NearestPlaces
from ..vectors import unit
from .evened import EvenedShapes
from .rays import RAYS, STEP, Rays, bends_along, cheapest_ring, rays_from

# In quads: the sizes the shape is evened over, and the pairs of them whose difference shows bumps.
BUMP_SIZES = (0.35, 0.7, 1.0, 1.5, 2.2, 3.2)
_PAIRS = ((0.35, 1.0), (0.7, 1.5), (0.7, 2.2), (1.0, 3.2))
# The sizes of the shape the rays run on and of the one that tells which way they start.
_GROUND, _FACING = 0.35, 0.7
# In quads: how far past the middle of two alike sides a bump may lie, and how near to it one is
# taken for one in the middle.
_PAST, _MIDDLE = 0.5, 0.8
# How far the rays run: so many times the size of the bump and so many quads more, up to a limit.
_REACH, _MORE, _FARTHEST = 3.2, 1.5, 9.0
# A place bends back by what it bends within a few steps less a share of what it bends within many.
_NEAR, _WIDE, _WIDE_SHARE = 3, 12, 0.25
# In degrees: past this a sharper bend is no better, what a step costs where no line may run, and
# the price of a slant.
_SHARPEST, _FORBIDDEN, _SLANT = 40.0, 60, 2.0
# The first step a line may run on: at least so many, and a share of the size of the bump.
_FIRST, _INSIDE = 4, 0.8
# In degrees: a line holds where the surface bends back by more.
_HOLDS = 4
# In quads and in degrees: a bump stands out at least this far. A lower one than the second has to
# be held nearly all round and to turn firmly.
_HEIGHT, _HIGH, _LOW_HELD, _LOW_TURN = 0.5, 0.7, 0.98, 35
# In quads: how long the line round it may be; and the share of it that has to hold.
_SHORTEST, _LONGEST, _HELD = 18, 40, 0.8
# How alike the walls under the line face, for it runs round no limb, and how much of a circle it
# is.
_ONE_WALL, _ROUND = 0.45, 0.55
# What a bump is worth: beyond these degrees and quads more of it counts no more.
_MOST_TURN, _MOST_HEIGHT, _MOST_AROUND = 30, 1.0, 24


@dataclass(frozen=True)
class Bump:
    middle: numpy.ndarray
    # In quads: how far it stands out, and how long the line round it is.
    height: float
    around: float
    in_middle: bool
    rays: Rays
    # On each ray: the step the line runs on, its place, and in degrees how the surface bends back.
    steps: numpy.ndarray
    ring: numpy.ndarray
    turns: numpy.ndarray

    @property
    def held(self) -> float:
        # The share of the line on which the surface bends back.
        return numpy.mean(self.turns > _HOLDS)

    @property
    def turn(self) -> float:
        return numpy.median(self.turns)

    @property
    def radius(self) -> float:
        # In quads.
        return (self.steps * STEP).mean()

    @property
    def worth(self) -> float:
        firm = self.held * min(self.turn, _MOST_TURN)
        high, long = min(self.height, _MOST_HEIGHT), min(self.around, _MOST_AROUND)
        return firm * high**0.5 * long**0.5


@dataclass(frozen=True)
class _Top:
    vertex: int
    # In quads: how far it stands out, and the size of what stands out.
    height: float
    size: float
    # 1 for a bump, -1 for a hollow.
    way: int


class BumpSearch:
    # mirror: where the plane between two alike sides stands. Then one side is enough.
    def __init__(self, shapes: EvenedShapes, mirror: float | None) -> None:
        self._shapes, self._quad, self._mirror = shapes, shapes.quad, mirror
        ground = shapes.at(_GROUND), shapes.triangles
        self.walls: Walls = triangle_tree(*ground)
        self._nearest = NearestPlaces(*ground)

    def bumps(self) -> list[Bump]:
        # One for each form, the most worth first.
        found = [bump for bump in map(self._ringed, self._tops()) if self._fits(bump)]
        kept: list[Bump] = []
        for bump in sorted(found, key=lambda bump: -bump.worth):
            if not any(self._same(bump, other) for other in kept):
                kept.append(bump)
        return kept

    def _same(self, one: Bump, other: Bump) -> bool:
        away = numpy.linalg.norm(other.middle - one.middle) / self._quad
        return away < max(one.radius, other.radius)

    def _tops(self) -> Iterator[_Top]:
        shapes, points = self._shapes, self._shapes.points
        for small, large in _PAIRS:
            apart = shapes.at(small) - shapes.at(large)
            heights = (apart * shapes.normals(large)).sum(axis=1) / self._quad
            for way in (1, -1):
                for vertex in self._highest(way * heights, large):
                    if (
                        self._mirror is None
                        or points[vertex, 0] > self._mirror - _PAST * self._quad
                    ):
                        yield _Top(vertex, way * heights[vertex], large, way)

    def _highest(self, heights: numpy.ndarray, size: float) -> list[int]:
        # The vertices with none higher beside them, the highest first and none near another.
        first, second = self._shapes.pairs.T
        lower = numpy.zeros(len(heights), dtype=bool)
        lower[first[heights[first] < heights[second]]] = True
        lower[second[heights[second] < heights[first]]] = True
        tops = numpy.flatnonzero(~lower & (heights > _HEIGHT))
        points, kept = self._shapes.points, []
        for top in tops[numpy.argsort(-heights[tops])].tolist():
            away = numpy.linalg.norm(points[kept] - points[top], axis=1)
            if (away > size * self._quad).all():
                kept.append(top)
        return kept

    def _ringed(self, top: _Top) -> Bump:
        middle, facing, in_middle = self._seat(top.vertex)
        reach = min(_REACH * top.size + _MORE, _FARTHEST)
        rays = rays_from(self._nearest, middle, facing, self._quad, reach)
        back = bends_along(rays, _NEAR) - _WIDE_SHARE * bends_along(rays, _WIDE)
        back = _with_neighbours(top.way * back)
        inner, outer = max(_FIRST, int(_INSIDE * top.size / STEP)), back.shape[1] - _NEAR
        prices = -numpy.minimum(back, _SHARPEST)
        prices[:, :inner] += _FORBIDDEN
        prices[:, outer:] += _FORBIDDEN
        steps, every = cheapest_ring(prices, inner, outer, _SLANT), numpy.arange(RAYS)
        ring = rays.places[every, steps]
        around = numpy.linalg.norm(ring - numpy.roll(ring, 1, axis=0), axis=1).sum() / self._quad
        return Bump(middle, top.height, around, in_middle, rays, steps, ring, back[every, steps])

    def _seat(self, vertex: int) -> tuple[numpy.ndarray, numpy.ndarray, bool]:
        # Where the rays start and the way the surface faces there. A bump that lies on the plane
        # between the sides starts right on it.
        place = self._shapes.at(_GROUND)[vertex]
        facing = self._shapes.normals(_FACING)[vertex]
        if self._mirror is None or abs(place[0] - self._mirror) >= _MIDDLE * self._quad:
            return place, facing, False
        place = numpy.array(self.walls.find_nearest([self._mirror, *place[1:]])[0])
        place[0] = self._mirror
        return place, unit(facing * [0, 1, 1]), True

    def _fits(self, bump: Bump) -> bool:
        high = bump.height >= _HIGH or (bump.held >= _LOW_HELD and bump.turn >= _LOW_TURN)
        if not high or not _SHORTEST <= bump.around <= _LONGEST or bump.held < _HELD:
            return False
        out, ahead = bump.ring - bump.middle, numpy.roll(bump.ring, -1, axis=0) - bump.middle
        area = numpy.linalg.norm(cross(out, ahead), axis=1).sum() / 2 / self._quad**2
        if 4 * numpy.pi * area / bump.around**2 <= _ROUND:
            return False
        facing = self.walls.nearest(bump.ring)[1]
        return numpy.linalg.norm(facing.mean(axis=0)) > _ONE_WALL


def _with_neighbours(values: numpy.ndarray) -> numpy.ndarray:
    # Each ray with a half of itself and a quarter of the ones beside it.
    before, after = numpy.roll(values, 1, axis=0), numpy.roll(values, -1, axis=0)
    return 0.5 * values + 0.25 * before + 0.25 * after
