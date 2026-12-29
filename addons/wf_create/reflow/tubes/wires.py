# Which of the tubes are taken off a shape, and the oval at every place of one, read from its walls.
from collections.abc import Sequence
from dataclasses import dataclass

import numpy

from ...services.polylines import lengths_along, placed
from .cells import Cells
from .centre_line import across, carried, evenly_spaced, smoothed, ways_ahead
from .search import TubeLine

# In quads: a thinner tube would need quads of half the size all along, and stays a detail.
_THINNEST = 0.4
# In radii how long, and how far its radii may be spread: a wire is long and of one width, a finger
# short and pointed. Beside a wire shorter rods go too, and pegs with a round tip.
_WIRE, _ROD, _PEG_UNEVEN = (40.0, 0.2), (15.0, 0.25), 0.1
# From one place of the line to the next, in radii, and over how many of them it is smoothed.
SPACING, _SMOOTH = 0.35, 3.0
# The directions round the line, and in how many of them there must be a wall to read the oval.
_SLICES, _FEWEST_SLICES = 24, 14
# Over how many places the ovals are evened, and how far the mean radius of one may be from the
# usual one.
_OVALS_WIDTH, _OVAL_RANGE = 4.0, (0.75, 1.25)
# In radii, the distance between the balls that fill a tube.
_BALLS = 0.2


@dataclass(frozen=True)
class Tube:
    # By place: where the middle is, and two ways across.
    points: numpy.ndarray
    first: numpy.ndarray
    second: numpy.ndarray
    # By place the mean radius, and how far the radius grows with the cosine and the sine of twice
    # the angle.
    ovals: numpy.ndarray
    # The usual mean radius, and the radius of the balls the tube was found with.
    radius: float
    ball: float
    # For the first and the last end, where a round tip closes it.
    tips: tuple[numpy.ndarray | None, numpy.ndarray | None]


def without_details(lines: Sequence[TubeLine], quad: float) -> list[TubeLine]:
    # What is taken off: nothing where there is no wire.
    lines = [line for line in lines if line.radius >= _THINNEST * quad]
    if not any(_is_like(line, *_WIRE) for line in lines):
        return []
    return [line for line in lines if _is_like(line, *_WIRE) or _is_beside_wire(line)]


def _is_like(line: TubeLine, long: float, uneven: float) -> bool:
    return line.length >= long and line.uneven <= uneven


def _is_beside_wire(line: TubeLine) -> bool:
    peg = any(tip is not None for tip in line.tips) and line.uneven <= _PEG_UNEVEN
    return _is_like(line, *_ROD) or peg


def tube_of(line: TubeLine, points: numpy.ndarray, normals: numpy.ndarray, walls: Cells) -> Tube:
    # points, normals: of the shape. walls: the cells of these points.
    places = smoothed(evenly_spaced(line.points, SPACING * line.radius), _SMOOTH)
    ways = ways_ahead(places)
    first = carried(ways, across(ways[0]))
    second = numpy.cross(ways, first)
    ovals = numpy.full((len(places), 3), numpy.nan)
    for at, place in enumerate(places):
        near = walls.within(place, 2.6 * line.radius)
        over, facing = points[near] - place, normals[near]
        beside = numpy.abs(over @ ways[at]) < SPACING * line.radius
        over, facing = over[beside], facing[beside]
        x, y = over @ first[at], over @ second[at]
        away = numpy.hypot(x, y) + 1e-12
        outside = (facing @ first[at] * x + facing @ second[at] * y) / away > 0.75
        angles = numpy.arctan2(y[outside], x[outside])
        ovals[at] = _oval(away[outside], angles, line.radius)
    ovals = _evened(ovals, line.radius)
    return Tube(places, first, second, *ovals, line.radius, line.tips)


def _oval(away: numpy.ndarray, angles: numpy.ndarray, radius: float) -> numpy.ndarray:
    # Of the walls nearest to the middle; each direction round it counts the same.
    slices = ((angles + numpy.pi) / (2 * numpy.pi) * _SLICES).astype(int) % _SLICES
    nearest = numpy.full(_SLICES, numpy.inf)
    numpy.minimum.at(nearest, slices, away)
    inner = away < nearest[slices] + 0.35 * radius
    away, angles, slices = away[inner], angles[inner], slices[inner]
    if len(numpy.unique(slices)) >= _FEWEST_SLICES:
        weight = numpy.sqrt(numpy.bincount(slices, minlength=_SLICES)[slices])
        swing = numpy.stack((numpy.ones(len(angles)), *_twice(angles)), axis=1)
        oval = numpy.linalg.lstsq(swing / weight[:, None], away / weight, rcond=None)[0]
        if 0.7 * radius < oval[0] < 2 * radius:
            return oval
    return numpy.full(3, numpy.nan)


def _twice(angles: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    return numpy.cos(2 * angles), numpy.sin(2 * angles)


def _evened(ovals: numpy.ndarray, radius: float) -> tuple[numpy.ndarray, float]:
    # Also the usual mean radius. Where no oval could be read the ones beside it count, or the usual
    # one.
    read = ~numpy.isnan(ovals[:, :1])
    if not read.any():
        ovals, read = numpy.tile([radius, 0.0, 0.0], (len(ovals), 1)), ~read
    usual = numpy.median(ovals[read[:, 0]], axis=0)
    known = smoothed(read.astype(float), _OVALS_WIDTH)
    even = smoothed(numpy.where(read, ovals, 0), _OVALS_WIDTH) / numpy.maximum(known, 1e-6)
    even[known[:, 0] < 0.2] = usual
    low, high = _OVAL_RANGE
    even[:, 0] = numpy.clip(even[:, 0], low * usual[0], high * usual[0])
    return even, usual[0]


def balls_in(tube: Tube) -> numpy.ndarray:
    # Balls that fill a tube, by the row: the middle and the radius.
    points, (mean, cosine, sine) = tube.points, tube.ovals.T
    widest = mean + numpy.hypot(cosine, sine)
    first, last = tube.tips
    if first is not None:
        points, widest = numpy.vstack((first, points)), numpy.append(widest[0], widest)
    if last is not None:
        points, widest = numpy.vstack((points, last)), numpy.append(widest, widest[-1])
    lengths = lengths_along(points)
    count = int(lengths[-1] / (_BALLS * tube.radius)) + 2
    balls = numpy.column_stack((points, widest))
    return placed(numpy.linspace(0, lengths[-1], count), lengths, balls)
