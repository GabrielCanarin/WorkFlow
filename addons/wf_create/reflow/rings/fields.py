# The net inside an opening: rings that go round as its edge does, and a field of straight rows in
# the middle, whose four corners are the only irregular points.
from collections.abc import Sequence
from dataclasses import dataclass

import numpy


@dataclass(frozen=True)
class Field:
    quads: numpy.ndarray
    # The points of the edge and of each ring after it, all in the same order.
    rings: numpy.ndarray
    # How many quads in the middle, the last ones.
    inner: int


def corners_of(across: int, along: int, shift: int | numpy.ndarray) -> numpy.ndarray:
    # Where on the edge the corners of the field lie, for each shift.
    places = numpy.array([0, across, across + along, 2 * across + along])
    return numpy.add.outer(shift, places) % (2 * (across + along))


def field_of(loop: Sequence[int], rings: int, across: int, shift: int, first: int) -> Field:
    # loop: the edge of the opening. first: the number of the first new point.
    count = len(loop)
    along = count // 2 - across
    new = first + numpy.arange(rings * count).reshape(rings, count)
    rows = numpy.concatenate((numpy.array(loop)[None], new))
    outer, inner = rows[:-1], rows[1:]
    beside = (numpy.roll(outer, -1, axis=1), numpy.roll(inner, -1, axis=1))
    ringed = numpy.stack((outer, *beside, inner), axis=2).reshape(-1, 4)
    grid = numpy.empty((across + 1, along + 1), dtype=numpy.int64)
    rim = numpy.roll(rows[-1], -shift)
    grid[:-1, 0], grid[-1, :-1] = rim[:across], rim[across : across + along]
    grid[:0:-1, -1] = rim[across + along : 2 * across + along]
    grid[0, :0:-1] = rim[2 * across + along :]
    middle = first + rings * count + numpy.arange((across - 1) * (along - 1))
    grid[1:-1, 1:-1] = middle.reshape(across - 1, along - 1)
    corners = (grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:])
    quads = numpy.concatenate((ringed, numpy.stack(corners, axis=2).reshape(-1, 4)))
    return Field(quads, rows, across * along)
