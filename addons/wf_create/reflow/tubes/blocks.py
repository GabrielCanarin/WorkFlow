# A block of quads that closes a ring with an even number of vertices.
from collections.abc import Sequence

import numpy


def rim_of_block(rows: int, columns: int) -> numpy.ndarray:
    # The corners of so many rows and columns of quads that lie on the rim, once round from the
    # first one on, along the first row to begin with: their rows and their columns.
    return numpy.array(
        [
            *((0, column) for column in range(columns)),
            *((row, columns) for row in range(rows)),
            *((rows, column) for column in range(columns, 0, -1)),
            *((row, 0) for row in range(rows, 0, -1)),
        ]
    ).T


def block_over(ring: Sequence[int], free: int) -> tuple[numpy.ndarray, int]:
    # The quads, and how many vertices there are inside: they are numbered from `free` on.
    rows = len(ring) // 4
    columns = len(ring) // 2 - rows
    numbers = numpy.empty((rows + 1, columns + 1), dtype=int)
    numbers[*rim_of_block(rows, columns)] = ring
    inner = numbers[1:-1, 1:-1]
    inner[:] = free + numpy.arange(inner.size).reshape(inner.shape)
    return quads_between(numbers), inner.size


def quads_between(numbers: numpy.ndarray) -> numpy.ndarray:
    # The quads between vertices that lie in rows and columns.
    corners = numbers[:-1, :-1], numbers[:-1, 1:], numbers[1:, 1:], numbers[1:, :-1]
    return numpy.stack(corners, axis=2).reshape(-1, 4)


def _block(columns: int) -> tuple[int, int]:
    # How many quads wide and high the block is that closes a ring.
    wide = max(1, columns // 4)
    return wide, columns // 2 - wide


def capped(
    ring: numpy.ndarray, places: numpy.ndarray, free: int
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # A block of quads over a ring with an even number of points: its inner points, numbered from
    # `free` on, and the quads.
    wide, high = _block(len(ring))
    columns, rows = rim_of_block(high, wide)
    numbers = numpy.zeros((wide + 1, high + 1), dtype=int)
    block = numpy.zeros((*numbers.shape, 3))
    numbers[rows, columns], block[rows, columns] = ring, places
    u, v = (numpy.arange(1, size) / size for size in (wide, high))
    u, v = u[:, None, None], v[None, :, None]
    between = (1 - v) * block[1:-1, :1] + v * block[1:-1, -1:]
    between = (between + (1 - u) * block[:1, 1:-1] + u * block[-1:, 1:-1]) / 2
    inner = numbers[1:-1, 1:-1]
    inner[:] = free + numpy.arange(inner.size).reshape(inner.shape)
    return between.reshape(-1, 3), quads_between(numbers)
