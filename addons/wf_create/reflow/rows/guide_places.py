# A guide as places at even steps: where it runs, which way, and how far along.
from dataclasses import dataclass
from functools import cached_property

import numpy

from ...services.polylines import Line, Spots, lengths_along, placed, point_tree
from ..vectors import soft_unit


@dataclass(frozen=True)
class GuidePlaces:
    closed: bool
    points: numpy.ndarray
    ways: numpy.ndarray
    along: numpy.ndarray

    @cached_property
    def tree(self) -> Spots:
        return point_tree(self.points)

    @property
    def length(self) -> float:
        return float(self.along[-1])


def spaced(line: Line, step: float) -> GuidePlaces:
    # At most `step` apart. A closed line runs on over its first place.
    lengths = lengths_along(line.points)
    count = max(3, int(numpy.ceil(lengths[-1] / step)) + 1)
    return _places(line, lengths, count, runs_on=line.closed)


def evenly(line: Line, step: float) -> GuidePlaces:
    # A little less than `step` apart, however the line ends.
    lengths = lengths_along(line.points)
    return _places(line, lengths, max(3, int(lengths[-1] / step) + 2), runs_on=False)


def _places(line: Line, lengths: numpy.ndarray, count: int, *, runs_on: bool) -> GuidePlaces:
    wanted = numpy.linspace(0, lengths[-1], count)
    points = placed(wanted, lengths, line.points)
    ways = numpy.gradient(points, axis=0)
    if runs_on:
        ways[0] = ways[-1] = (points[1] - points[-2]) / 2
    return GuidePlaces(line.closed, points, soft_unit(ways), wanted)
