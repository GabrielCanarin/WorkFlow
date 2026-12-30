# Where the rows of a band lie along its profile: at the lines of the shape that go round it, thin
# beside them, evenly between.
from collections.abc import Sequence
from dataclasses import dataclass

import numpy

from ...services.polylines import Line, point_tree
from .profiles import Profile

# The angles a line round a body is read at.
LINE_TURNS = numpy.linspace(-numpy.pi, numpy.pi, 73)[:-1]
# In quads, how far from the profile a line may lie, and how much of its way may lead along the
# profile. A piece of a line has more places than so many.
_ON, _ALONG, _FEWEST = 0.8, 0.35, 4
# In parts of the circle: how many there are, and the share of them where a line has to be.
_PARTS, _LEAST_ROUND = 36, 0.6
# In radians, how wide a place of a line weighs in, and how far away the next one may be.
_WEIGHT, _GAP = 0.09, 0.2
_EASED = 8
# How high a row beside a line is, as a share of the usual height, and over how many rows that
# grows.
_THIN, _GROWING = 0.45, 3.0
_MOST_ROWS = 300
# In quads, how far from the ends of a band the first line may be, and from the middle of a cap.
_FROM_END, _FROM_MIDDLE = 1.2, 2.0
# Inside the last line of a cap so many rows go on; fewer and lower ones in one with less than this
# radius, in quads.
_CAP_ROWS, _SMALL_CAP_ROWS, _SMALL_CAP, _SMALL_CAP_HIGH = 3, 2, 8.0, 0.8


@dataclass(frozen=True)
class RoundLine:
    # A line of the shape that goes round a band: its usual place on the profile, and the one at
    # each of the turns.
    place: float
    places: numpy.ndarray

    def at(self, turns: numpy.ndarray) -> numpy.ndarray:
        return read_round(turns, LINE_TURNS, self.places)


@dataclass(frozen=True)
class Rows:
    # The place of each row on the profile, and by number of the row the line it lies on.
    places: numpy.ndarray
    lines: dict[int, RoundLine]


def half_turn(turns: numpy.ndarray) -> numpy.ndarray:
    # The same angles, between minus and plus half a turn.
    return (turns + numpy.pi) % (2 * numpy.pi) - numpy.pi


def read_round(turns: numpy.ndarray, at: numpy.ndarray, values: numpy.ndarray) -> numpy.ndarray:
    # Values given at angles from minus half a turn on, at any others.
    turns = half_turn(turns)
    return numpy.interp(turns, numpy.append(at, numpy.pi), numpy.append(values, values[0]))


def spread_round(
    at: numpy.ndarray, turns: numpy.ndarray, values: numpy.ndarray, wide: float, least: float
) -> numpy.ndarray:
    # The mean of the values round each angle, those within `wide` the most.
    off = half_turn(turns - at[:, None])
    weights = least + numpy.exp(-((off / wide) ** 2))
    return (values * weights).sum(axis=1) / weights.sum(axis=1)


def lines_round(band: Profile, lines: Sequence[Line], quad: float) -> list[RoundLine]:
    # Closed ones, or pieces that together go round most of the circle, in the order of the band.
    turns, places = _on_band(band, lines, quad)
    if not len(turns):
        return []
    wide = int(quad / band.step)
    parts = (turns * _PARTS / 2 / numpy.pi).astype(int) % _PARTS
    covered = numpy.zeros(len(band))
    for place in range(len(band)):
        first, last = numpy.searchsorted(places, [place - wide / 2, place + wide / 2 + 1e-9])
        covered[place] = len(numpy.unique(parts[first:last])) / _PARTS
    found = []
    while covered.max() > _LEAST_ROUND:
        best = numpy.flatnonzero(covered >= covered.max() - 0.02)
        place = int(best[numpy.argmin(abs(best - numpy.median(best)))])
        near = numpy.abs(places - place) <= wide * 0.75
        found.append(_line_from(turns[near], places[near]))
        apart = int(1.1 * wide)
        covered[max(0, place - apart) : place + apart + 1] = 0
    return sorted(found, key=lambda line: line.place)


def _on_band(
    band: Profile, lines: Sequence[Line], quad: float
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The turns and the places of all points of the lines that go round, by place.
    profile = point_tree(numpy.pad(band.points, ((0, 0), (0, 1))))
    turns, places = [numpy.zeros(0)], [numpy.zeros(0)]
    for line in lines:
        points = numpy.concatenate((line.points, line.points[:1])) if line.closed else line.points
        points = points[::2]
        x, y, height = band.axis.reckoned(points)
        level = numpy.zeros(len(points))
        nearest, _ = profile.nearest(numpy.stack((numpy.hypot(x, y), height, level), axis=1))
        x, y = x - band.middles[nearest, 0], y - band.middles[nearest, 1]
        nearest, away = profile.nearest(numpy.stack((numpy.hypot(x, y), height, level), axis=1))
        steps = numpy.linalg.norm(numpy.diff(points, axis=0), axis=1)
        rising = numpy.abs(numpy.diff(nearest)) * band.step
        good = away < _ON * quad
        good[1:] &= rising < _ALONG * steps + 1e-9
        if good.sum() > _FEWEST:
            turns.append(numpy.arctan2(y, x)[good])
            places.append(nearest[good].astype(float))
    turns, places = numpy.concatenate(turns), numpy.concatenate(places)
    order = numpy.argsort(places)
    return turns[order], places[order]


def _line_from(turns: numpy.ndarray, places: numpy.ndarray) -> RoundLine:
    off = numpy.abs(half_turn(turns - LINE_TURNS[:, None]))
    met = (off < _GAP).any(axis=1)
    # Over a gap the row goes on from one side to the other.
    line = numpy.interp(
        LINE_TURNS,
        LINE_TURNS[met],
        spread_round(LINE_TURNS, turns, places, _WEIGHT, 1e-6)[met],
        period=2 * numpy.pi,
    )
    for _ in range(_EASED):
        line = 0.25 * numpy.roll(line, 1) + 0.5 * line + 0.25 * numpy.roll(line, -1)
    return RoundLine(float(numpy.median(places)), line)


@dataclass(frozen=True)
class Extent:
    # In places of the profile: where a band is laid from and to. radii: by place, of a band that
    # ends in a cap.
    start: float
    end: float
    radii: numpy.ndarray | None


def rows_between(extent: Extent, lines: Sequence[RoundLine], high: float, quad: float) -> Rows:
    # high: how far a row is from the next one. quad: both in places of the profile.
    capped = extent.radii is not None
    after = extent.start + _FROM_END * quad
    before = extent.end - (_FROM_MIDDLE if capped else _FROM_END) * quad
    stops = [(line.place, line) for line in lines if after < line.place < before]
    if not capped:
        stops.append((extent.end, None))
    places, on_line = [extent.start], {}
    start, thin = extent.start, 1.0
    for place, line in stops:
        ends = thin, _THIN if line else 1.0
        count = max(1, round(_rows_wanted(place - start, high, ends)))
        places += list(start + _spread(place - start, count, ends)[1:])
        if line:
            on_line[len(places) - 1] = line
        start, thin = place, _THIN
    if capped:
        places += _cap_rows(places[-1], extent.radii, high)
    return Rows(numpy.array(places), on_line)


def _cap_rows(start: float, radii: numpy.ndarray, high: float) -> list[float]:
    # radii: in quads.
    count, share = _CAP_ROWS, 1
    if radii[int(start)] <= _SMALL_CAP:
        count, share = _SMALL_CAP_ROWS, _SMALL_CAP_HIGH
    heights = numpy.minimum(1, _THIN + (1 - _THIN) * numpy.arange(1, count + 1) / 3)
    return list(start + numpy.cumsum(heights) * high * share)


def _heights(count: int, ends: tuple[float, float]) -> numpy.ndarray:
    # Of so many rows as a share of the usual height, with those at both ends given.
    first, last = ends
    from_start = numpy.arange(count) + 0.5
    return numpy.minimum(1, first + (1 - first) * from_start / _GROWING) * numpy.minimum(
        1, last + (1 - last) * (count - from_start) / _GROWING
    )


def _spread(way: float, count: int, ends: tuple[float, float]) -> numpy.ndarray:
    heights = numpy.concatenate(([0], numpy.cumsum(_heights(count, ends))))
    return way * heights / heights[-1]


def _rows_wanted(way: float, high: float, ends: tuple[float, float]) -> float:
    for count in range(1, _MOST_ROWS):
        filled = _heights(count, ends).sum() * high
        if filled >= way:
            return count - (filled - way) / high / max(1e-9, filled / count / high)
    return _MOST_ROWS
