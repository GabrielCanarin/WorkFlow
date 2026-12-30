# A mesh as the search for limbs sees it: how far its places are from each other along it, smooth
# fields over it and the closed lines where a field has one value.
import ctypes
import itertools
from collections.abc import Sequence
from functools import cached_property
from typing import Self

import numpy

from ...services.surface_topology import halves
from ..native import LIBRARY, address, as_doubles, as_indices
from ..quad_mesh import QuadMesh, edges_of

# How stiff the edge across from a corner may be, so that thin triangles do not tear a field.
_SOFTEST, _STIFFEST = 0.05, 5.0
_LEAST_STIFFNESS = 1e-12
_FIELD_ROUNDS = 3000


class Terrain:
    def __init__(
        self, points: numpy.ndarray, triangles: numpy.ndarray, ways: numpy.ndarray
    ) -> None:
        # ways: the pairs of places one may go between.
        self.points, self.triangles = as_doubles(points), triangles
        self._neighbours = _neighbours(self.points, ways)
        first, second, weight = self._stiffness = edge_stiffness(self.points, triangles)
        count = len(points)
        around = numpy.bincount(first, weight, count) + numpy.bincount(second, weight, count)
        self._total_stiffness = around + _LEAST_STIFFNESS

    @classmethod
    def of_quads(cls, mesh: QuadMesh) -> Self:
        across = (mesh.quads[:, [0, 2]], mesh.quads[:, [1, 3]])
        ways = numpy.concatenate((edges_of(mesh.quads), *across))
        return cls(mesh.points, halves(mesh.quads), ways)

    @classmethod
    def of_triangles(cls, points: numpy.ndarray, triangles: numpy.ndarray) -> Self:
        return cls(points, triangles, edges_of(triangles))

    @cached_property
    def used(self) -> numpy.ndarray:
        return numpy.unique(self.triangles)

    @cached_property
    def level_lines(self) -> "LevelLines":
        return LevelLines(self.points, self.triangles)

    def distances(self, sources: Sequence[int], limit: float = numpy.inf) -> numpy.ndarray:
        first, to, length = self._neighbours
        sources, away = as_indices(sources), numpy.empty(len(self.points))
        LIBRARY.limbs_ways(
            len(away),
            address(first),
            address(to),
            address(length),
            len(sources),
            address(sources),
            ctypes.c_double(limit),
            address(away),
        )
        return away

    def smooth_field(self, values: numpy.ndarray, free: numpy.ndarray) -> numpy.ndarray:
        # The values stay where the field is not free.
        first, second, weight = self._stiffness
        return relaxed(first, second, weight, self._total_stiffness, values, free, _FIELD_ROUNDS)

    def outflow(self, field: numpy.ndarray, places: numpy.ndarray) -> float:
        # How much of a field leaves these places.
        first, second, weight = self._stiffness
        flow = weight * (field[first] - field[second])
        count = len(self.points)
        away = numpy.bincount(first, flow, count) - numpy.bincount(second, flow, count)
        return -away[places].sum()


class LevelLines:
    # Closed lines on triangles, for many levels of one mesh.
    def __init__(self, points: numpy.ndarray, triangles: numpy.ndarray) -> None:
        sides = numpy.sort(numpy.stack((triangles, numpy.roll(triangles, -1, 1)), 2), axis=2)
        names = sides[..., 0] * (len(points) + 1) + sides[..., 1]
        names, numbers = numpy.unique(names, return_inverse=True)
        self._edges, self._places = len(names), len(points)
        # The compiled lines read the points where they are.
        self._points = as_doubles(points)
        self._release = LIBRARY.limbs_level_lines_free
        self._lines = ctypes.c_void_p(
            LIBRARY.limbs_level_lines_new(
                len(triangles),
                address(as_indices(triangles)),
                address(as_indices(numbers.ravel())),
                self._edges,
                address(self._points),
            )
        )

    def __del__(self) -> None:
        if hasattr(self, "_lines"):
            self._release(self._lines)

    def at(self, values: numpy.ndarray, level: float) -> list[numpy.ndarray]:
        if len(values) != self._places:
            raise ValueError(f"{len(values)} values for {self._places} places.")
        values = as_doubles(values)
        places = numpy.empty((self._edges, 3))
        ends = numpy.empty(self._edges, dtype=numpy.int32)
        count = LIBRARY.limbs_level_lines_at(
            self._lines, address(values), ctypes.c_double(level), address(places), address(ends)
        )
        first = numpy.r_[0, ends[:count]]
        return [places[start:end].copy() for start, end in itertools.pairwise(first)]


def _neighbours(
    points: numpy.ndarray, ways: numpy.ndarray
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    # Where the neighbours of each place start, all of them and how far each one is.
    source, to = numpy.concatenate((ways, ways[:, ::-1])).T
    order = numpy.argsort(source, kind="stable")
    source, to = source[order], to[order]
    count = numpy.bincount(source, minlength=len(points))
    length = numpy.linalg.norm(points[source] - points[to], axis=1)
    return as_indices(numpy.r_[0, numpy.cumsum(count)]), as_indices(to), as_doubles(length)


def girth(loop: numpy.ndarray) -> float:
    # The length of a closed line.
    return float(numpy.linalg.norm(loop - numpy.roll(loop, -1, 0), axis=1).sum())


def edge_stiffness(
    points: numpy.ndarray, triangles: numpy.ndarray
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    # Both ends of every side of every triangle and half the cotangent of the corner across from it.
    first, second, weight = [], [], []
    for corner in range(3):
        start, end, across = (triangles[:, (corner + ahead) % 3] for ahead in range(3))
        one, other = points[start] - points[across], points[end] - points[across]
        area = numpy.linalg.norm(numpy.cross(one, other), axis=1) + 1e-30
        first.append(numpy.minimum(start, end))
        second.append(numpy.maximum(start, end))
        weight.append(numpy.clip((one * other).sum(1) / area, _SOFTEST, _STIFFEST) / 2)
    return numpy.concatenate(first), numpy.concatenate(second), numpy.concatenate(weight)


def relaxed(  # noqa: PLR0913, PLR0917 - the edges, what is held and what pulls
    first: numpy.ndarray,
    second: numpy.ndarray,
    weight: numpy.ndarray,
    stiffness: numpy.ndarray,
    values: numpy.ndarray,
    free: numpy.ndarray,
    rounds: int,
    load: numpy.ndarray | None = None,
) -> numpy.ndarray:
    # The smooth field over a net of edges; more rounds than these make no difference to its lines.
    first, second = as_indices(first), as_indices(second)
    weight, stiffness = as_doubles(weight), as_doubles(stiffness)
    free, field = free.astype(numpy.int8), numpy.array(values, dtype=numpy.float64)
    LIBRARY.limbs_smooth_field(
        len(field),
        len(first),
        address(first),
        address(second),
        address(weight),
        address(stiffness),
        address(free),
        None if load is None else address(load),
        address(field),
        rounds,
    )
    return field
