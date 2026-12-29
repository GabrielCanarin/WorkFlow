# A grid of quads over a closed ring with an even number of edges.
from collections.abc import Collection
from dataclasses import dataclass

import numpy

# What a corner that is not square costs against an edge that is not one quad long.
_SLANT = 2


@dataclass(frozen=True)
class RingGrid:
    # The vertices are those of the ring in its order, then `inside`.
    quads: numpy.ndarray
    inside: numpy.ndarray

    def named(self, ring: list[int], first: int) -> numpy.ndarray:
        # With the names of the ring in a mesh, and new ones from `first`.
        return numpy.concatenate((ring, numpy.arange(first, first + len(self.inside))))[self.quads]


def ring_grid(
    ring: numpy.ndarray, quad: float, joined: Collection[tuple[int, int]] = ()
) -> RingGrid | None:
    # The one whose edges are nearest to one quad and whose corners are squarest. `joined`: places
    # of the ring that an edge outside of it joins already, both ways round.
    count = len(ring)
    half, least, best = count // 2, numpy.inf, None
    for rows in range(1, half // 2 + 1):
        columns = half - rows
        for turn in range(half if rows == columns else count):
            grid = _grid(ring, turn, rows, columns)
            if joined and _joins_again(grid.quads, count, joined):
                continue
            cost = _cost(numpy.concatenate((ring, grid.inside))[grid.quads], quad)
            if cost < least:
                least, best = cost, grid
    return best


def _grid(ring: numpy.ndarray, turn: int, rows: int, columns: int) -> RingGrid:
    count = len(ring)
    names = numpy.empty((rows + 1, columns + 1), dtype=numpy.int64)
    way = (turn + numpy.arange(count + 1)) % count
    names[0] = way[: columns + 1]
    names[:, -1] = way[columns : columns + rows + 1]
    names[-1, ::-1] = way[columns + rows : 2 * columns + rows + 1]
    names[::-1, 0] = way[2 * columns + rows :]
    within = rows - 1, columns - 1
    names[1:-1, 1:-1] = count + numpy.arange(within[0] * within[1]).reshape(within)
    down = (numpy.arange(1, rows) / rows)[:, None, None]
    aside = (numpy.arange(1, columns) / columns)[None, :, None]
    top, bottom = ring[names[0, 1:-1]][None], ring[names[-1, 1:-1]][None]
    left, right = ring[names[1:-1, 0]][:, None], ring[names[1:-1, -1]][:, None]
    first, second, third, fourth = ring[names[[0, 0, -1, -1], [0, -1, 0, -1]]]
    inside = top * (1 - down) + bottom * down + left * (1 - aside) + right * aside
    inside = inside - (
        first * (1 - down) * (1 - aside)
        + second * (1 - down) * aside
        + third * down * (1 - aside)
        + fourth * down * aside
    )
    corners = (names[:-1, :-1], names[:-1, 1:], names[1:, 1:], names[1:, :-1])
    return RingGrid(numpy.stack(corners, axis=-1).reshape(-1, 4), inside.reshape(-1, 3))


def _joins_again(quads: numpy.ndarray, count: int, joined: Collection[tuple[int, int]]) -> bool:
    ends = numpy.stack((quads, numpy.roll(quads, -1, axis=1)), axis=2).reshape(-1, 2)
    across = (ends[:, 1] - ends[:, 0]) % count
    inner = (ends.max(axis=1) < count) & (across != 1) & (across != count - 1)
    return any((one, other) in joined for one, other in ends[inner].tolist())


def _cost(corners: numpy.ndarray, quad: float) -> float:
    sides = numpy.roll(corners, -1, axis=1) - corners
    lengths = numpy.maximum(numpy.linalg.norm(sides, axis=2), 1e-9)
    sides /= lengths[:, :, None]
    slant = numpy.abs((sides * numpy.roll(sides, 1, axis=1)).sum(axis=2)).mean()
    return float((numpy.log(lengths / quad) ** 2).mean() + _SLANT * slant)
