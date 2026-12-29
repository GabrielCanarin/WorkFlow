# The skin of a solid where its tubes are taken away: the walls beside them close over the scars.
import ctypes
from dataclasses import dataclass

import numpy

from ...services.solid import Mesh
from ..native import LIBRARY, THREADS, address, as_doubles, as_indices


@dataclass(frozen=True)
class Solid:
    points: numpy.ndarray
    triangles: numpy.ndarray
    # Which triangles near the tubes stay.
    staying: numpy.ndarray


def skin_without(
    solid: Solid, whole: Mesh, balls: numpy.ndarray, cell: float, reach: float
) -> Mesh:
    # In quads, about one cell large. balls: they cover the tubes. Farther than `reach` from them
    # the skin is the one of `whole`, the same solid with its gaps closed.
    points, triangles, balls = (
        as_doubles(solid.points),
        as_indices(solid.triangles),
        as_doubles(balls),
    )
    staying = numpy.ascontiguousarray(solid.staying, dtype=numpy.uint8)
    whole_points, whole_triangles = as_doubles(whole[0]), as_indices(whole[1])
    sizes = (ctypes.c_longlong * 2)()
    made = LIBRARY.tubes_skin_new(
        address(points),
        address(triangles),
        ctypes.c_longlong(len(triangles)),
        address(staying),
        address(whole_points),
        address(whole_triangles),
        ctypes.c_longlong(len(whole_triangles)),
        address(balls),
        ctypes.c_longlong(len(balls)),
        ctypes.c_double(cell),
        ctypes.c_double(reach),
        THREADS,
        sizes,
    )
    if not made:
        raise MemoryError("There is not enough memory to take the tubes off this shape.")
    made = ctypes.c_void_p(made)
    skin = numpy.empty((sizes[0], 3)), numpy.empty((sizes[1], 4), dtype=numpy.int64)
    LIBRARY.tubes_skin_take(made, address(skin[0]), address(skin[1]))
    LIBRARY.tubes_skin_free(made)
    return skin
