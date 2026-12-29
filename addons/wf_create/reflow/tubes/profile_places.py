# The points of a profile, each with the way it looks: the nearest one that looks the way a place
# asks for. A profile is a line in a half plane that turns round an axis.
import ctypes

import numpy

from ..native import LIBRARY, THREADS, address, as_doubles


class ProfilePlaces:
    def __init__(self, points: numpy.ndarray, ways: numpy.ndarray, cell: float) -> None:
        points, ways = as_doubles(points), as_doubles(ways)
        self._free = LIBRARY.tubes_profile_free
        self._profile = ctypes.c_void_p(
            LIBRARY.tubes_profile_new(
                len(points), address(points), address(ways), ctypes.c_double(cell)
            )
        )

    def __del__(self) -> None:
        self._free(self._profile)

    def nearest(
        self, places: numpy.ndarray, ways: numpy.ndarray, reach: float, facing: float = 0.8
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        # The number of the point, -1 where there is none, and how far it is. facing: the least
        # cosine between both ways.
        places, ways = as_doubles(places), as_doubles(ways)
        nearest = numpy.empty(len(places), dtype=numpy.int32)
        away = numpy.empty(len(places))
        LIBRARY.tubes_profile_nearest(
            self._profile,
            len(places),
            address(places),
            address(ways),
            ctypes.c_double(reach),
            ctypes.c_double(facing),
            address(nearest),
            address(away),
            THREADS,
        )
        return nearest, away
