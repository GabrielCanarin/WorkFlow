# The lines of the shape that cross a piece of surface round a limb: where, how far round, and
# whether they run round the limb, along it or aslant.
from collections.abc import Sequence
from dataclasses import dataclass

import numpy
from mathutils.bvhtree import BVHTree

from ...services.polylines import Line, lengths_along, placed
from ...services.surface_topology import unit
from .chart import Chart
from .skin import Skin

# In quads: how closely the lines are sampled, how far off the piece they may lie, and how far to
# each side of a line the way the surface faces is compared.
_SPACING, _OFF, _TO_SIDE = 0.5, 0.6, 0.6
_LEAST_SAMPLES = 3
# In degrees: a surface that turns less than the first across the line asks for nothing, the more
# the way over the second it turns the more, and even the softest line counts for a little.
_SOFT, _SHARP, _LEAST_WEIGHT = 20, 30, 0.02


@dataclass(frozen=True)
class LinePlaces:
    points: numpy.ndarray
    along: numpy.ndarray
    turn: numpy.ndarray
    # How much of its way a line goes along the limb, from 0 to 1.
    steepness: numpy.ndarray
    # The way it stands for, in quads.
    lengths: numpy.ndarray

    @classmethod
    def none(cls) -> "LinePlaces":
        return cls(numpy.zeros((0, 3)), *numpy.zeros((4, 0)))

    @classmethod
    def together(cls, parts: Sequence["LinePlaces"]) -> "LinePlaces":
        names = ("points", "along", "turn", "steepness", "lengths")
        return cls(*(numpy.concatenate([getattr(part, name) for part in parts]) for name in names))

    def chosen(self, which: numpy.ndarray) -> "LinePlaces":
        return LinePlaces(
            self.points[which],
            self.along[which],
            self.turn[which],
            self.steepness[which],
            self.lengths[which],
        )


def lines_across(chart: Chart, lines: Sequence[Line], quad: float) -> LinePlaces:
    return _places_of(chart, lines, quad, None, 0)


def sharp_lines_across(
    chart: Chart, lines: Sequence[Line], quad: float, skin: Skin, bend: float
) -> LinePlaces:
    # The softer the surface turns across a line, the shorter it counts. bend: what the limb itself
    # turns there, in degrees.
    return _places_of(chart, lines, quad, skin, bend)


def _places_of(
    chart: Chart, lines: Sequence[Line], quad: float, skin: Skin | None, bend: float
) -> LinePlaces:
    piece = _Piece(chart, quad)
    low, high = chart.points.min(axis=0) - quad, chart.points.max(axis=0) + quad
    parts = []
    for line in lines:
        points = _sampled(line, quad)
        if not ((points > low) & (points < high)).all(axis=1).any():
            continue
        flat = piece.flat(points)
        ways = numpy.gradient(points, axis=0)
        lengths = numpy.linalg.norm(ways, axis=1) / quad
        steepness = numpy.clip(numpy.abs(numpy.gradient(flat[:, 0])) / lengths, 0, 1)
        if skin is not None:
            sharpness = _sharpness(skin, points, unit(ways), _TO_SIDE * quad, bend)
            lengths = lengths * (_LEAST_WEIGHT + (1 - _LEAST_WEIGHT) * sharpness)
        places = LinePlaces(points, *flat.T, steepness, lengths)
        parts.append(places.chosen(numpy.isfinite(steepness) & numpy.isfinite(flat).all(axis=1)))
    return LinePlaces.together(parts) if parts else LinePlaces.none()


class _Piece:
    def __init__(self, chart: Chart, quad: float) -> None:
        self._chart, self._reach = chart, _OFF * quad
        self._tree = BVHTree.FromPolygons(chart.points.tolist(), chart.triangles.tolist())
        self._corners = chart.flat_corners()

    def flat(self, places: numpy.ndarray) -> numpy.ndarray:
        # The way along and the turn of each place, not a number off the piece.
        flat = numpy.full((len(places), 2), numpy.nan)
        for index, place in enumerate(places.tolist()):
            found, _, triangle, _ = self._tree.find_nearest(place, self._reach)
            if found is not None:
                flat[index] = self._opened(numpy.array(found), triangle)
        return flat

    def _opened(self, place: numpy.ndarray, triangle: int) -> numpy.ndarray:
        origin, one, other = self._chart.points[self._chart.triangles[triangle]]
        right, up, to = one - origin, other - origin, place - origin
        rr, ru, uu, tr, tu = right @ right, right @ up, up @ up, to @ right, to @ up
        area = rr * uu - ru * ru + 1e-30
        second, third = (uu * tr - ru * tu) / area, (rr * tu - ru * tr) / area
        corners = self._corners[triangle]
        return corners[0] * (1 - second - third) + corners[1] * second + corners[2] * third


def _sampled(line: Line, quad: float) -> numpy.ndarray:
    lengths = lengths_along(line.points)
    count = max(_LEAST_SAMPLES, int(lengths[-1] / (_SPACING * quad)) + 1)
    return placed(numpy.linspace(0, lengths[-1], count), lengths, line.points)


def _sharpness(
    skin: Skin, points: numpy.ndarray, ways: numpy.ndarray, aside: float, bend: float
) -> numpy.ndarray:
    side = unit(numpy.cross(ways, skin.facing_at(points)))
    right, left = (skin.facing_at(points + way * aside * side) for way in (1, -1))
    turn = numpy.degrees(numpy.arccos(numpy.clip((right * left).sum(axis=1), -1, 1)))
    return numpy.clip((turn - _SOFT - bend) / _SHARP, 0, 1)
