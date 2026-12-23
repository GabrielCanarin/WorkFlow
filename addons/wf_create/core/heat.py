# The numbers behind the heat map: how far apart the largest and the smallest quads are, and how
# high a detail stands before it deserves quads instead of a normal map.

import math
from enum import Enum

# Shares of the size of the mesh. Below each one, the detail around a vertex stops counting; the
# relief moves through them, and the first one lets everything count.
RELIEF_HEIGHTS = (0.0, 0.003, 0.0045, 0.0065, 0.0088)

# With all the detail, how many times larger the quads of a cold place come out than those of a hot
# one, measured on real pieces. The engine evens the sizes out, so it is asked for more; past this
# it makes the difference smaller again.
_LARGER, _ASKED = 2.25, 4.6


def example_sides(detail: float) -> tuple[float, float]:
    # The largest and the smallest quad, where the mean one has a side of 1.
    return _LARGER ** (detail / 2), _LARGER ** (-detail / 2)


def asked_growth(detail: float) -> float:
    # From the hottest to the coldest place, as a power of e.
    return detail * math.log(_ASKED)


def level_shares(relief: float) -> tuple[float, ...]:
    # How much each level counts. Only two do at a time, so the map moves without steps.
    place = relief * (len(RELIEF_HEIGHTS) - 1)
    return tuple(max(0.0, 1 - abs(place - level)) for level in range(len(RELIEF_HEIGHTS)))


class Brush(Enum):
    NONE = "None"
    PAINT = "Paint"
    BLEND = "Blend"


def places_between(
    start: tuple[float, float], end: tuple[float, float], spacing: float
) -> list[tuple[float, float]]:
    # Where the brush touches on its way to the mouse. The end only when it is far enough.
    steps = int(math.dist(start, end) / spacing)
    if not steps:
        return []
    share = spacing / math.dist(start, end)
    return [
        (
            start[0] + (end[0] - start[0]) * share * step,
            start[1] + (end[1] - start[1]) * share * step,
        )
        for step in range(1, steps + 1)
    ]
