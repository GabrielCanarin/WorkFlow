# Cuts edges of a mesh of triangles in half, with the triangles beside them in as many as it takes.
from dataclasses import dataclass
from typing import Self

import numpy

from .surface_topology import face_normals

# Two rounds halve every edge, so this is enough for one a billion times too long.
_ROUNDS = 60
# A triangle that is less high than this share of the longest edge stays as long as it is: cut, a
# needle becomes thousands.
_NEEDLE = 0.1


@dataclass(frozen=True)
class Sides:
    # Both ends of every edge, and by triangle the number of each of its three edges.
    ends: numpy.ndarray
    of: numpy.ndarray

    @classmethod
    def named(cls, triangles: numpy.ndarray, count: int) -> Self:
        pairs = numpy.sort(numpy.stack((triangles, numpy.roll(triangles, -1, axis=1)), axis=2))
        # One number for each edge sorts faster than two.
        first, second = pairs.reshape(-1, 2).astype(numpy.int64).T
        names, side = numpy.unique(first * count + second, return_inverse=True)
        return cls(numpy.stack(numpy.divmod(names, count), axis=1), side.reshape(-1, 3))

    def around(self, inside: numpy.ndarray) -> numpy.ndarray:
        # The ends of the edges around some of the triangles.
        uses = numpy.bincount(self.of[inside].ravel(), minlength=len(self.ends))
        return self.ends[uses == 1]


def split(
    points: numpy.ndarray, triangles: numpy.ndarray, sides: Sides, cut: numpy.ndarray
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # `cut`: by edge, whether it gets a new point in its middle.
    side, middle = sides.of, numpy.full(len(sides.ends), -1)
    middle[cut] = len(points) + numpy.arange(cut.sum())
    points = numpy.concatenate((points, points[sides.ends[cut]].mean(axis=1)))
    uses = cut[side].sum(axis=1)
    pieces = [triangles[uses == 0]]
    (a, b, c), (ab, bc, ca) = triangles[uses == 3].T, middle[side[uses == 3]].T
    pieces += [numpy.stack(each, axis=1) for each in ((a, ab, ca), (b, bc, ab), (c, ca, bc))]
    pieces.append(numpy.stack((ab, bc, ca), axis=1))
    for turn in range(3):
        corners, own = numpy.roll(triangles, -turn, axis=1), numpy.roll(side, -turn, axis=1)
        first, second = cut[own[:, 0]], cut[own[:, 1]]
        one, two = (uses == 1) & first, (uses == 2) & first & second
        (a, b, c), new = corners[one].T, middle[own[one, 0]]
        pieces += [numpy.stack((a, new, c), axis=1), numpy.stack((new, b, c), axis=1)]
        (a, b, c), (ab, bc, _) = corners[two].T, middle[own[two]].T
        pieces += [numpy.stack(each, axis=1) for each in ((ab, b, bc), (a, ab, bc), (a, bc, c))]
    return points, numpy.concatenate(pieces)


def finer(
    points: numpy.ndarray, triangles: numpy.ndarray, longest: float
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The same surface without an edge longer than that, but for those of needles.
    for _ in range(_ROUNDS):
        sides = Sides.named(triangles, len(points))
        ends = points[sides.ends]
        lengths = numpy.linalg.norm(ends[:, 0] - ends[:, 1], axis=1)
        most = numpy.take_along_axis(sides.of, lengths[sides.of].argmax(axis=1)[:, None], axis=1)
        length = lengths[most[:, 0]]
        high = 2 * face_normals(points, triangles)[1] > _NEEDLE * longest * length
        cut = numpy.zeros(len(lengths), dtype=bool)
        cut[most[high & (length > longest)]] = True
        if not cut.any():
            break
        points, triangles = split(points, triangles, sides, cut)
    return points, triangles
