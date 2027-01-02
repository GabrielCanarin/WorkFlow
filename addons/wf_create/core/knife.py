# The part of the screen that a stroke cuts off. Places are in pixels.
import math
from collections.abc import Sequence

from .pen import Place

# Farther than any mesh reaches over the screen.
_FAR = 1e6
# How much of the end of a stroke says which way it goes on.
_TIP = 40.0
_QUARTER = math.pi / 2


def cut_off(stroke: Sequence[Place], *, closed: bool) -> list[Place]:
    # The outline of one side of it. A stroke that stays open goes on straight past both ends, like
    # a knife, and everything to its right is cut off.
    if closed:
        return list(stroke)
    middle = stroke[len(stroke) // 2]
    first, last = _beyond(stroke[::-1], middle), _beyond(stroke, middle)
    return [first, *stroke, last, *_round(last, first, middle)]


def _beyond(stroke: Sequence[Place], middle: Place) -> Place:
    tip = stroke[-1]
    before = next((place for place in reversed(stroke) if math.dist(place, tip) >= _TIP), stroke[0])
    way = math.atan2(tip[1] - before[1], tip[0] - before[0])
    return _far_from(middle, way)


def _round(start: Place, end: Place, middle: Place) -> list[Place]:
    # The corners on the way round to the other end, turning right all the time.
    first, last = (math.atan2(end[1] - middle[1], end[0] - middle[0]) for end in (start, end))
    turn = (first - last) % math.tau
    return [
        _far_from(middle, first - step * _QUARTER) for step in range(1, math.ceil(turn / _QUARTER))
    ]


def _far_from(middle: Place, way: float) -> Place:
    return middle[0] + _FAR * math.cos(way), middle[1] + _FAR * math.sin(way)
