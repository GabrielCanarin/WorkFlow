# What the eye minds about the rings round a soft swell and all that was evened with them: crowding,
# slant, waves, folds and where the irregular points lie.
from dataclasses import dataclass

import numpy

from ..native import NearestPlaces
from ..quad_mesh import QuadMesh
from ..vectors import unit
from .measures import Shapes, shapes_of

# In degrees: corners less far from square than this are not bad. As logarithms: how much narrower
# and wider than asked for a quad may be.
_FINE, _NARROWER, _WIDER = 25, 0.15, 0.25
# Slant hardly counts in the rings, which run as the line does.
_IN_RINGS = 1e-6
# So that a quad without any width has a logarithm too.
_LEAST_SIDE = 1e-9
# As a cosine: a quad whose worst corner faces farther away is folded.
_FOLDED = 0.15
# In quads: irregular points nearer than this to the plane between two alike sides count more.
_BESIDE_MIDDLE = 1.6
# From here on the worst corner and the least width of all count too.
_WORST, _LEAST_WIDTH = 60, 0.5


@dataclass(frozen=True)
class Asked:
    # The quads that were evened: how long a side is to be, how the rows round the form run, how
    # much each quad counts and which of them lie in the rings.
    quads: numpy.ndarray
    side: float
    way: numpy.ndarray
    weights: numpy.ndarray
    ringed: numpy.ndarray


@dataclass(frozen=True)
class Marks:
    score: float
    # The worst corner in degrees, the least width as a share of a side, and how many are folded.
    worst: float
    least: float
    folded: int


def marks_of(points: numpy.ndarray, asked: Asked, ground: NearestPlaces, more: float) -> Marks:
    # more: what is minded besides the shapes of the quads.
    corners = points[asked.quads]
    facing = ground(corners.mean(axis=1))[1]
    shapes = shapes_of(QuadMesh(points, asked.quads), facing)
    slants, weights = shapes.slants, asked.weights
    narrow, wide = _widths(shapes, asked.side)
    in_rings = numpy.where(asked.ringed, _IN_RINGS, weights)
    worst, least = float(slants.max()), float(numpy.exp(narrow.min()))
    folded = int((shapes.upright < _FOLDED).sum())
    crowded = numpy.clip(-narrow - _NARROWER, 0, None) ** 2
    score = (
        0.12 * _mean(slants.mean(axis=1), weights)
        + 0.25 * _mean(numpy.clip(slants.max(axis=1) - _FINE, 0, None), weights)
        + 9 * _mean(crowded, weights) ** 0.5
        + 4 * _mean(numpy.clip(wide - _WIDER, 0, None) ** 2, weights) ** 0.5
        + 0.12 * _mean(_turned(shapes, facing, asked.way), in_rings)
        + more
        + 3 * max(0, worst - _WORST) / 20
        + 3 * max(0, _LEAST_WIDTH - least) / 0.1
        + 20 * folded
    )
    return Marks(score, worst, least, folded)


def irregular_price(places: numpy.ndarray, around: numpy.ndarray, side: float) -> float:
    # Irregular points are better far apart and with hardly more or fewer quads round them than
    # four. around: how many.
    away = numpy.linalg.norm(places[:, None] - places[None], axis=2)
    numpy.fill_diagonal(away, numpy.inf)
    near = numpy.maximum(0, 1 - away.min(axis=1, initial=numpy.inf) / side)
    return float((1 + near + 3 * (numpy.abs(around - 4) > 1)).sum())


def beside_middle(places: numpy.ndarray, mirror: float, side: float) -> int:
    return int((numpy.abs(places[:, 0] - mirror) < _BESIDE_MIDDLE * side).sum())


def off_the_line(ring: numpy.ndarray, line: numpy.ndarray, hold: numpy.ndarray) -> float:
    # How far a ring runs from the line where that holds. hold: at each point of the ring.
    away = numpy.linalg.norm(ring[:, None] - line[None], axis=2).min(axis=1)
    return float(_mean(away, hold))


def _mean(values: numpy.ndarray, weights: numpy.ndarray) -> float:
    return (values * weights).sum() / weights.sum()


def _widths(shapes: Shapes, side: float) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The lesser and the greater width of each quad against the side asked for, as logarithms.
    first, second, third, fourth = shapes.lengths.T
    across, along = (first + third) / 2, (second + fourth) / 2
    widths = numpy.log(numpy.maximum((across, along), _LEAST_SIDE * side) / side)
    return widths.min(axis=0), widths.max(axis=0)


def _turned(shapes: Shapes, facing: numpy.ndarray, way: numpy.ndarray) -> numpy.ndarray:
    # In degrees: how far each quad is turned from the rows round the form.
    flat = unit(way - (way * facing).sum(axis=1)[:, None] * facing)
    own = unit(shapes.sides[:, 0] - shapes.sides[:, 2])
    turned = numpy.degrees(numpy.arccos(numpy.clip(numpy.abs((own * flat).sum(axis=1)), 0, 1)))
    return numpy.minimum(turned, 90 - turned)
