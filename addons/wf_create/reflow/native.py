# The compiled library of the reflow steps, and its searches that several of them need.
import ctypes
import os
import weakref

import numpy

from ..services.library import opened
from .quad_mesh import QuadMesh

# The steps have to give the same with any number of threads.
THREADS = min(8, os.cpu_count() or 1)

# The functions that give back an object of the library, or a number that is not whole.
_OBJECTS = (
    "surface_new",
    "walls_new",
    "finish_new",
    "line_world_new",
    "lines_new",
    "lines_mesh",
    "weave_shape_new",
    "woven_mesh",
    "discs_new",
    "refill_shape_new",
    "refilled_mesh",
    "rejoined_mesh",
    "plates_new",
    "rims_new",
    "polished_mesh",
    "limbs_level_lines_new",
    "tubes_cells_new",
    "tubes_cloud_new",
    "tubes_profile_new",
    "tubes_skin_new",
)

LIBRARY = opened(
    "reflow", dict.fromkeys(_OBJECTS, ctypes.c_void_p) | {"rims_size": ctypes.c_double}
)


def address(values: numpy.ndarray | None) -> ctypes.c_void_p | None:
    return None if values is None else values.ctypes.data_as(ctypes.c_void_p)


def as_doubles(values: numpy.ndarray) -> numpy.ndarray:
    return numpy.ascontiguousarray(values, dtype=numpy.float64)


def as_indices(values: numpy.ndarray) -> numpy.ndarray:
    return numpy.ascontiguousarray(values, dtype=numpy.int32)


class NearestPlaces:
    # The nearest places on a surface of triangles, for many points at once.
    def __init__(self, points: numpy.ndarray, triangles: numpy.ndarray) -> None:
        points, triangles = as_doubles(points), as_indices(triangles)
        given = address(points), len(triangles), address(triangles)
        self.tree = ctypes.c_void_p(LIBRARY.surface_new(*given, THREADS))
        weakref.finalize(self, LIBRARY.surface_free, self.tree)

    def __call__(
        self, points: numpy.ndarray
    ) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]:
        # For each point the place, the normal there, its triangle and how far it is.
        points = as_doubles(points).reshape(-1, 3)
        places, normals = numpy.empty_like(points), numpy.empty_like(points)
        triangles = numpy.empty(len(points), dtype=numpy.int32)
        distances = numpy.empty(len(points))
        found = map(address, (places, normals, triangles, distances))
        LIBRARY.surface_nearest(self.tree, len(points), address(points), *found, THREADS)
        return places, normals, triangles, distances


def folded_points(mesh: QuadMesh) -> numpy.ndarray:
    points, quads = as_doubles(mesh.points), as_indices(mesh.quads)
    folded = numpy.zeros(len(points), dtype=numpy.int8)
    given = address(quads), address(points), address(folded)
    LIBRARY.folded_points(len(points), len(quads), *given)
    return folded > 0


def nearest_index(places: numpy.ndarray, points: numpy.ndarray) -> numpy.ndarray:
    # Which of the places is the nearest to each point.
    places, points = as_doubles(places), as_doubles(points)
    nearest = numpy.empty(len(points), dtype=numpy.int32)
    given = len(places), address(places), len(points), address(points)
    LIBRARY.nearest_index(*given, address(nearest), THREADS)
    return nearest
