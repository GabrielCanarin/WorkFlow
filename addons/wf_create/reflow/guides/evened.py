# Values and shapes over a mesh evened round after round, and the way an evened shape faces.
from collections.abc import Sequence

import numpy

from ...services.surface_topology import cross, vertex_sum
from ..native import LIBRARY, THREADS, address, as_indices
from ..quad_mesh import edges_of
from ..vectors import unit


def evened(values: numpy.ndarray, pairs: numpy.ndarray, rounds: int) -> numpy.ndarray:
    # Each round takes every point halfway to the mean of the ones it shares an edge with.
    values, pairs = numpy.array(values, dtype=float, order="C"), as_indices(pairs)
    width = values.size // max(len(values), 1)
    LIBRARY.guides_evened(
        len(values), width, address(values), len(pairs), address(pairs), rounds, THREADS
    )
    return values


def rounds_over(reach: float, edge: float) -> int:
    # How many rounds even out what is smaller than `reach`, on edges as long as `edge`.
    return int((reach / edge) ** 2 * 2) + 1


def median_length(points: numpy.ndarray, pairs: numpy.ndarray) -> float:
    return numpy.median(numpy.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1))


def vertex_normals(points: numpy.ndarray, triangles: numpy.ndarray) -> numpy.ndarray:
    a, b, c = (points[triangles[:, corner]] for corner in range(3))
    across = numpy.repeat(cross(b - a, c - a), 3, axis=0)
    return unit(vertex_sum(len(points), triangles.ravel(), across))


class EvenedShapes:
    # A shape evened over several sizes, each made from the one before.
    def __init__(
        self,
        points: numpy.ndarray,
        triangles: numpy.ndarray,
        quad: float,
        sizes: Sequence[float],
    ) -> None:
        # sizes: in quads, from small to large.
        self.points, self.triangles, self.quad = points, triangles, quad
        self.pairs = edges_of(triangles)
        self.edge = median_length(points, self.pairs)
        self._shapes: dict[float, numpy.ndarray] = {}
        self._normals: dict[float, numpy.ndarray] = {}
        done = 0
        for size in sizes:
            rounds = max(done, rounds_over(size * quad, self.edge))
            points, done = evened(points, self.pairs, rounds - done), rounds
            self._shapes[size] = points

    def at(self, size: float) -> numpy.ndarray:
        return self._shapes[size]

    def normals(self, size: float) -> numpy.ndarray:
        if size not in self._normals:
            self._normals[size] = vertex_normals(self._shapes[size], self.triangles)
        return self._normals[size]
