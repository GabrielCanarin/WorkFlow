# Splits the long edges of a surface, which keeps its shape: a flat side made of two triangles has
# nothing in the middle to measure.
from collections.abc import Callable

import numpy

from .surface_topology import Surface, half_edges

# Every round halves what is too long. Folded slivers would go on for ever, each one leaving another
# as long as itself.
_ROUNDS = 12

# Which new triangles come out of one whose first, first two or three sides are split, as numbers
# of its corners (0 to 2) and of the middles of its sides (3 to 5).
_PIECES = {
    1: ((0, 3, 2), (3, 1, 2)),
    2: ((3, 1, 4), (0, 3, 4), (0, 4, 2)),
    3: ((0, 3, 5), (3, 1, 4), (5, 4, 2), (3, 4, 5)),
}


def split_long_edges(surface: Surface, longest: float) -> Surface:
    points, triangles = split_edges(
        surface.points,
        surface.triangles,
        lambda first, second: numpy.linalg.norm(second - first, axis=1) > longest,
    )
    return surface if triangles is surface.triangles else Surface.of(points, triangles)


def split_edges(
    points: numpy.ndarray,
    triangles: numpy.ndarray,
    too_long: Callable[[numpy.ndarray, numpy.ndarray], numpy.ndarray],
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # In half, as many times as it takes. Whatever else the points carry is split with them.
    # An edge between two old points was short enough the last time.
    old = 0
    for _ in range(_ROUNDS):
        ends = numpy.sort(half_edges(triangles), axis=1)
        pairs, edge_of = numpy.unique(ends, axis=0, return_inverse=True)
        edge_of = edge_of.reshape(-1, 3)
        first, second = points[pairs].transpose(1, 0, 2)
        long = pairs[:, 1] >= old
        long[long] = too_long(first[long], second[long])
        if not long.any():
            break
        old = len(points)
        middle = numpy.cumsum(long) - 1 + old
        points = numpy.concatenate((points, (first + second)[long] / 2))
        split = long[edge_of]
        amount = split.sum(axis=1)
        # The first side to split goes first; of two, the one whose follower is split as well.
        leading = split.astype(int) + (split & numpy.roll(split, -1, axis=1))
        turned = (leading.argmax(axis=1)[:, None] + numpy.arange(3)) % 3
        corners = numpy.take_along_axis(triangles, turned, axis=1)
        middles = numpy.take_along_axis(middle[edge_of], turned, axis=1)
        known = numpy.concatenate((corners, middles), axis=1)
        triangles = numpy.concatenate(
            [triangles[amount == 0]]
            + [
                known[amount == count][:, piece]
                for count, pieces in _PIECES.items()
                for piece in pieces
            ]
        )
    return points, triangles
