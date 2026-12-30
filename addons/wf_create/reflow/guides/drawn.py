# All the corner lines of a shape as guides: what leads the rows of any shape but a smooth one with
# two alike sides. The strong ones first, led on along weaker ones, then weaker ones where there is
# room.
from dataclasses import dataclass

import numpy

from ...services.corner_steps import READ_IN
from ...services.polylines import Line, length_of, lengths_along, point_tree, smoothed
from ...services.step_meshes import side_of
from ...services.surface_corners import bend_of, held
from ...services.surface_topology import Walls, triangle_tree
from ..measure import quad_side
from ..shape import Surface
from .joining import Corner, joined
from .led_on import led_on
from .strength import within
from .stretches import STEP, stretches
from .taken import Taken
from .tracks import laid_evenly

# With few quads the lines lie a little closer: they are drawn for quads of this share.
_FEW_QUADS = 0.95
# In quads of the search for corners: a straight piece worth a row of its own is found with half.
_HELD = 0.5
# In quads: the gap two corner lines close, and how far lines stay from each other.
_GAP, _ROOM = 3.5, 1.7
# What a closed line is worth more than any open one, and the length in quads that still counts.
_CLOSED_WORTH, _LONG = 1e6, 30


@dataclass(frozen=True)
class _Choice:
    # In degrees: how much the surface turns across a line. In quads: how long it is.
    bend: float
    length: float


_STRONG, _WEAK = _Choice(22, 8), _Choice(12, 5)
# In quads: a line comes back onto itself where it is so near to a place so far back on it.
_LAP_NEAR, _LAP = 0.7, 8
# A little more than what counts, for a search that rounds.
_SPARE = 1.01
# In quads: what is left over beside a lap stays when it is so far from it and so long.
_LEFT_AWAY, _LEFT_LONG = 1, 5
# In quads: the room a weaker line needs and its length.
_WEAK_ROOM, _WEAK_LENGTH = 4, 8
# In quads: a line longer than this whose end lies so near to its first third is closed there.
_CLOSING, _CLOSING_GAP = 8, 0.8
_CALMING, _CALM_ROUNDS = 3, 3
# In degrees within so many quads: where a line turns more the field does not follow it. The parts
# between are so many quads long.
_TIGHT, _TURN_WITHIN, _PART = 45, 2.5, 4
# In quads: how far the field stays from what one side has for itself, and the parts left of a line.
_OFF, _OFF_PART = 1.5, 5


@dataclass(frozen=True)
class Drawn:
    # Where rows lie.
    lines: list[Line]
    # What the way the quads run follows: with the places where the sides differ, and without them.
    field: list[Line]
    shared_field: list[Line]


def all_lines(surface: Surface, count: int, *, fine: bool) -> Drawn:
    # fine: whether there are far more quads than the shape needs.
    side = quad_side(surface.points, surface.triangles, count)
    quad = side if fine else side * _FEW_QUADS
    walls = triangle_tree(surface.points, surface.triangles)
    corners = _laid(joined(_corners(surface, walls), _GAP * quad), walls, quad)
    strong, weak = (_apart(corners, choice, quad) for choice in (_STRONG, _WEAK))
    lines = [
        part for line in led_on(strong or weak, weak, quad) for part in _closed_laps(line, quad)
    ]
    lines = [_calmed(line, walls) for line in _with_weaker(lines, weak, quad)]
    field = [part for line in lines for part in _cut_at_turns(line, quad)]
    shared = _off_unlike(field, surface, quad) or field
    return Drawn(lines, field or lines, shared or lines)


def _corners(surface: Surface, walls: Walls) -> list[Corner]:
    # The corners are read in a side of their own, whatever quads are asked for.
    side = side_of((surface.calm, surface.triangles), READ_IN)
    lines = held(surface.corners, walls, _HELD * side)
    return [Corner(line, bend_of(line, walls, side)) for line in lines]


def _laid(corners: list[Corner], walls: Walls, quad: float) -> list[tuple[Corner, numpy.ndarray]]:
    # The corners a guide may follow and their places in even steps, closed ones first and then the
    # ones worth the most.
    chosen = [corner for corner in corners if _fits(corner, _WEAK, quad)]
    return [
        (corner, laid_evenly(walls, corner.line, quad))
        for corner in sorted(chosen, key=lambda corner: -_worth(corner, quad))
    ]


def _worth(corner: Corner, quad: float) -> float:
    length = min(corner.line.length / quad, _LONG)
    return _CLOSED_WORTH * corner.line.closed + corner.bend * length**0.5


def _fits(corner: Corner, choice: _Choice, quad: float) -> bool:
    return corner.bend >= choice.bend and corner.line.length >= choice.length * quad


def _apart(corners: list[tuple[Corner, numpy.ndarray]], choice: _Choice, quad: float) -> list[Line]:
    # No two lines run beside each other.
    kept, taken = [], Taken()
    for corner, points in corners:
        if not _fits(corner, choice, quad):
            continue
        line = Line(points, corner.line.closed)
        free = taken.free(points, _ROOM * quad)
        if free.all() or not line.closed:
            for part in _free_parts(line, free, choice.length / STEP):
                kept.append(part)
                taken.add(part.points)
    return kept


def _free_parts(line: Line, free: numpy.ndarray, fewest: float) -> list[Line]:
    # fewest: points.
    closed = line.closed and bool(free.all())
    return [
        Line(line.points[start:end], closed)
        for start, end in stretches(free)
        if end - start >= fewest
    ]


def _closed_laps(line: Line, quad: float) -> list[Line]:
    # A line that comes back onto itself is closed after one lap.
    points = line.points
    if line.closed:
        return [line]
    lengths = lengths_along(points) / quad
    place, before, away = within(point_tree(points), points, _SPARE * _LAP_NEAR * quad)
    back = (away < _LAP_NEAR * quad) & (lengths[place] - lengths[before] > _LAP)
    if not back.any():
        return [line]
    end = place[back].min()
    start = before[back & (place == end)].min()
    lap = Line(points[start:end], True)
    around, parts = Taken([lap.points]), [lap]
    for beyond in (points[:start], points[end:]):
        rest = beyond[around.free(beyond, _LEFT_AWAY * quad)]
        if length_of(rest) > _LEFT_LONG * quad and _longest_step(rest) < quad:
            parts.append(Line(rest))
    return parts


def _longest_step(points: numpy.ndarray) -> float:
    return numpy.linalg.norm(numpy.diff(points, axis=0), axis=1).max()


def _with_weaker(lines: list[Line], weaker: list[Line], quad: float) -> list[Line]:
    # Weaker lines too where there is room, the longest first.
    taken = Taken([line.points for line in lines])
    for line in sorted(weaker, key=lambda line: -length_of(line.points)):
        step = length_of(line.points) / len(line.points)
        free = taken.free(line.points, _WEAK_ROOM * quad)
        parts = _free_parts(line, free, _WEAK_LENGTH * quad / step)
        lines = lines + parts
        for part in parts:
            taken.add(part.points)
    return [_closed_at_end(line, quad) for line in lines]


def _closed_at_end(line: Line, quad: float) -> Line:
    points = line.points
    if line.closed or length_of(points) <= _CLOSING * quad:
        return line
    away = numpy.linalg.norm(points[-1] - points[: len(points) // 3], axis=1)
    start = int(away.argmin())
    return Line(points[start:], True) if away[start] < _CLOSING_GAP * quad else line


def _calmed(line: Line, walls: Walls) -> Line:
    for _ in range(_CALMING):
        line = Line(walls.nearest(smoothed(line, _CALM_ROUNDS).points)[0], line.closed)
    return line


def _cut_at_turns(line: Line, quad: float) -> list[Line]:
    if line.closed:
        return [line]
    points, places = line.points, numpy.arange(len(line.points))
    step = numpy.linalg.norm(numpy.diff(points, axis=0), axis=1).mean()
    reach = max(2, round(_TURN_WITHIN * quad / step))
    before = points - points[numpy.maximum(places - reach, 0)]
    behind = points[numpy.minimum(places + reach, len(points) - 1)] - points
    lengths = numpy.linalg.norm(before, axis=1) * numpy.linalg.norm(behind, axis=1)
    cosine = (before * behind).sum(axis=1) / (lengths + 1e-12)
    straight = numpy.degrees(numpy.arccos(numpy.clip(cosine, -1, 1))) < _TIGHT
    # At the ends there is too little of the line to tell.
    straight[: reach // 2] = straight[len(points) - reach // 2 :] = True
    return _parts_of(line, straight, step, _PART * quad)


def _off_unlike(lines: list[Line], surface: Surface, quad: float) -> list[Line]:
    if not surface.unlike.any():
        return lines
    unlike, parts = Taken([surface.clean[surface.unlike]]), []
    for line in lines:
        free = unlike.free(line.points, _OFF * quad)
        step = numpy.linalg.norm(numpy.diff(line.points, axis=0), axis=1).mean()
        parts += [line] if free.all() else _parts_of(line, free, step, _OFF_PART * quad)
    return parts


def _parts_of(line: Line, chosen: numpy.ndarray, step: float, longer: float) -> list[Line]:
    return [
        Line(line.points[start:end])
        for start, end in stretches(chosen)
        if (end - start) * step > longer
    ]
