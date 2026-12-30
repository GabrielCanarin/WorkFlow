# The ends of lines that may go on in one another across a small gap, the nearest two first.
import heapq
from dataclasses import dataclass

import numpy

from ..vectors import unit

# How many points tell which way the end of a line looks.
_END = 6


@dataclass(frozen=True)
class Meeting:
    # When two ends may meet. gap: the widest between them. facing and ahead: as cosines, how well
    # they face each other and how well the way over the gap follows one of them. touching: closer
    # than this the way over says nothing.
    gap: float
    facing: float
    ahead: float
    touching: float


class OpenEnds:
    # Of each line by its number: twice that is its start, one more its end. What two ends are to
    # each other does not change when others meet: only those of a new line are measured.
    def __init__(self, count: int, meeting: Meeting) -> None:
        # count: of all lines there will be.
        self._places, self._ways = numpy.zeros((2, 2 * count, 3))
        self._open = numpy.zeros(2 * count, dtype=bool)
        # How often a line came with this number: pairs of an earlier one no longer count.
        self._come = numpy.zeros(2 * count, dtype=int)
        self._meeting = meeting
        self._pairs: list[tuple[float, int, int, int, int]] = []

    def add(self, number: int, line: numpy.ndarray) -> None:
        both, own = (line, line[::-1]), slice(2 * number, 2 * number + 2)
        self._places[own] = [each[0] for each in both]
        inwards = [each[min(_END, len(each) - 1)] for each in both]
        self._ways[own] = unit(self._places[own] - inwards)
        self._come[own] += 1
        self._measure(2 * number)
        self._measure(2 * number + 1)
        self._open[own] = True

    def next_pair(self) -> tuple[int, int] | None:
        # They and the other ends of both lines are open no longer.
        while self._pairs:
            _, first, second, *come = heapq.heappop(self._pairs)
            pair = [first, second]
            if self._open[pair].all() and (self._come[pair] == come).all():
                for end in pair:
                    self._open[[end, end ^ 1]] = False
                return first, second
        return None

    def _measure(self, end: int) -> None:
        meeting, others = self._meeting, numpy.flatnonzero(self._open)
        over = self._places[others] - self._places[end]
        away = numpy.linalg.norm(over, axis=1)
        near = away < meeting.gap
        others, over, away = others[near], over[near], away[near]
        facing = -(self._ways[others] * self._ways[end]).sum(axis=1) > meeting.facing
        over, close = unit(over), away < meeting.touching
        ahead = (over * self._ways[end]).sum(axis=1) > meeting.ahead
        for found in numpy.flatnonzero(facing & (ahead | close)).tolist():
            self._push(float(away[found]), end, int(others[found]))
        ahead = (-over * self._ways[others]).sum(axis=1) > meeting.ahead
        for found in numpy.flatnonzero(facing & (ahead | close)).tolist():
            self._push(float(away[found]), int(others[found]), end)

    def _push(self, away: float, first: int, second: int) -> None:
        come = self._come[[first, second]].tolist()
        heapq.heappush(self._pairs, (away, first, second, *come))


def run_together(
    first: numpy.ndarray, second: numpy.ndarray, pair: tuple[int, int]
) -> numpy.ndarray:
    # The values along two lines as one: the first runs to its end that meets, the second away from
    # it.
    first_side, second_side = (end % 2 for end in pair)
    start = first[:: 1 if first_side else -1]
    return numpy.concatenate((start, second[:: -1 if second_side else 1]))
