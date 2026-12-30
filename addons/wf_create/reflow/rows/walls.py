# The walls of a mesh of quads and of the shape under it: which ones go through each other, moves
# that are taken back where they would, and where the wall of the shape is that faces the same way.
import ctypes
import weakref
from dataclasses import dataclass

import numpy

from ..native import LIBRARY, THREADS, NearestPlaces, address, as_doubles, as_indices

# As a cosine: a wall that turns more from a place is not the one the place is on.
_FACING = 0.2


@dataclass(frozen=True)
class Push:
    quad: float
    # In quads, how far a vertex may go from where it was.
    farthest: float
    rounds: int = 40
    # In quads, what is left between two walls that were pushed off each other.
    gap: float = 0.01


class Walls:
    # The same quads are asked about again and again while their vertices move.
    def __init__(self, quads: numpy.ndarray) -> None:
        quads = as_indices(quads)
        self._walls = ctypes.c_void_p(LIBRARY.walls_new(len(quads), address(quads)))
        weakref.finalize(self, LIBRARY.walls_free, self._walls)

    def crossings(self, points: numpy.ndarray) -> numpy.ndarray:
        # The pairs of quads that go through each other, the smaller number first, in order.
        count = LIBRARY.walls_crossings(self._walls, address(as_doubles(points)), THREADS)
        pairs = numpy.empty((count, 2), dtype=numpy.int32)
        LIBRARY.walls_crossing_pairs(self._walls, address(pairs))
        return pairs.astype(numpy.int64)

    def kept(
        self,
        before: numpy.ndarray,
        moved: numpy.ndarray,
        mates: numpy.ndarray | None = None,
        rounds: int = 60,
    ) -> numpy.ndarray:
        # `moved`, but as `before` round whatever crosses or folds in it and did not before.
        before, moved = as_doubles(before), numpy.array(moved, dtype=numpy.float64, order="C")
        mates = None if mates is None else as_indices(mates)
        places = map(address, (before, moved, mates))
        left = LIBRARY.walls_kept(self._walls, len(before), *places, rounds, THREADS)
        return before.copy() if left else moved

    def better(self, before: numpy.ndarray, moved: numpy.ndarray, quad: float) -> numpy.ndarray:
        # Place by place, `moved` only where it lowers the crossings and folds nothing.
        before, moved = as_doubles(before), numpy.array(moved, dtype=numpy.float64, order="C")
        places = map(address, (before, moved))
        LIBRARY.walls_better(self._walls, len(before), *places, ctypes.c_double(quad), THREADS)
        return moved

    def pushed_apart(
        self, points: numpy.ndarray, room: numpy.ndarray | None, push: Push
    ) -> tuple[numpy.ndarray, int]:
        # Where the vertices go, and how many pairs still cross. `room`: what each vertex wants
        # between its wall and the next one.
        points = numpy.array(points, dtype=numpy.float64, order="C")
        room = numpy.zeros(len(points)) if room is None else as_doubles(room)
        left = LIBRARY.walls_apart(
            self._walls,
            len(points),
            address(points),
            address(room),
            ctypes.c_double(push.quad),
            ctypes.c_double(push.farthest * push.quad),
            push.rounds,
            ctypes.c_double(push.gap),
            THREADS,
        )
        return points, left


class ShapeWalls:
    def __init__(self, nearest: NearestPlaces) -> None:
        self._nearest = nearest

    def facing(
        self, places: numpy.ndarray, normals: numpy.ndarray, within: float
    ) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
        # The nearest place that looks the same way, its normal and how far it is: -1 where there
        # is none `within`.
        places, normals = as_doubles(places), as_doubles(normals)
        found, ways = numpy.empty_like(places), numpy.empty_like(places)
        distances = numpy.empty(len(places))
        LIBRARY.surface_facing(
            self._nearest.tree,
            len(places),
            address(places),
            address(normals),
            ctypes.c_double(_FACING),
            ctypes.c_double(within),
            address(found),
            address(ways),
            address(distances),
            THREADS,
        )
        return found, ways, distances

    def thickness(
        self, places: numpy.ndarray, normals: numpy.ndarray, within: float, skip: float
    ) -> numpy.ndarray:
        # The way through the shape to the wall behind each place. Nothing nearer than `skip` is
        # taken for that wall.
        places, normals = as_doubles(places), as_doubles(normals)
        thickness = numpy.empty(len(places))
        LIBRARY.surface_thickness(
            self._nearest.tree,
            len(places),
            address(places),
            address(normals),
            ctypes.c_double(within),
            ctypes.c_double(skip),
            address(thickness),
            THREADS,
        )
        return thickness
