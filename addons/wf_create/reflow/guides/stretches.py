# Lines in even steps: how they run, where they go on without a break and values evened along them.
from itertools import pairwise

import numpy

from ..vectors import unit

# In quads, how far it is from one point of such a line to the next.
STEP = 0.25
# From so many points before to so many behind it is told which way a line runs.
_BESIDE = 3
# So many points to either side are evened.
_EVENED = 5


def stretches(chosen: numpy.ndarray) -> list[tuple[int, int]]:
    # Where each run of chosen places starts and where it is over.
    changes = numpy.diff(numpy.concatenate(([0], chosen.astype(int), [0])))
    return [(start, end) for start, end in numpy.flatnonzero(changes).reshape(-1, 2).tolist()]


def bridged(chosen: numpy.ndarray, gap: int) -> numpy.ndarray:
    # The same places and the gaps of fewer points than that between them.
    whole, runs = chosen.copy(), stretches(chosen)
    for (_, end), (start, _) in pairwise(runs):
        if start - end < gap:
            whole[end:start] = True
    return whole


def ways_of(points: numpy.ndarray, closed: bool) -> numpy.ndarray:
    # The way the line runs at each point. A closed one does not repeat its first point.
    if closed:
        return unit(numpy.roll(points, -_BESIDE, axis=0) - numpy.roll(points, _BESIDE, axis=0))
    places = numpy.arange(len(points))
    behind = numpy.minimum(places + _BESIDE, len(points) - 1)
    return unit(points[behind] - points[numpy.maximum(places - _BESIDE, 0)])


def evened_along(values: numpy.ndarray, closed: bool) -> numpy.ndarray:
    before, behind = (
        (values[-_EVENED:], values[:_EVENED])
        if closed
        else ([values[0]] * _EVENED, [values[-1]] * _EVENED)
    )
    wide = numpy.concatenate((before, values, behind))
    count = 2 * _EVENED + 1
    return numpy.convolve(wide, numpy.ones(count) / count, "valid")


def opened(points: numpy.ndarray, chosen: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    # A closed line from the first place on that is not chosen, so that no stretch passes its end.
    first = int(chosen.argmin())
    return numpy.roll(points, -first, axis=0), numpy.roll(chosen, -first)


def longest(runs: list[tuple[int, int]]) -> tuple[int, int]:
    return max(runs, key=lambda run: run[1] - run[0])
