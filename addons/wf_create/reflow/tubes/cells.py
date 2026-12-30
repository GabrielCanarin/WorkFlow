# Points in cubes, for many searches with a small reach.
import ctypes

import numpy

from ..native import LIBRARY, address, as_doubles


class Cells:
    def __init__(self, points: numpy.ndarray, size: float) -> None:
        self._count, points = len(points), as_doubles(points)
        self._free = LIBRARY.tubes_cells_free
        self._cells = ctypes.c_void_p(
            LIBRARY.tubes_cells_new(len(points), address(points), ctypes.c_double(size))
        )
        self._found = numpy.empty(len(points), dtype=numpy.int32)

    def __del__(self) -> None:
        self._free(self._cells)

    def within(self, place: numpy.ndarray, reach: float) -> numpy.ndarray:
        # Which points, cube by cube.
        place = as_doubles(place)
        count = LIBRARY.tubes_cells_within(
            self._cells, address(place), ctypes.c_double(reach), address(self._found)
        )
        return self._found[:count].copy()

    def from_balls(self, balls: numpy.ndarray, far: float) -> tuple[numpy.ndarray, numpy.ndarray]:
        # balls: by the row, the middle and the radius. How far each point is from the nearest one,
        # `far` where none is as near as that, and from the middle of one, in its radii.
        balls, away = as_doubles(balls), numpy.full(self._count, far)
        shares = numpy.full(self._count, numpy.inf)
        LIBRARY.tubes_from_balls(
            self._cells,
            len(balls),
            address(balls),
            ctypes.c_double(far),
            address(away),
            address(shares),
        )
        return away, shares
