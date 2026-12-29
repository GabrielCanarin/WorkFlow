# A mesh that the library made: copied, and given back.
import ctypes

import numpy

from ..native import LIBRARY, address
from ..quad_mesh import QuadMesh


def taken(made: int) -> QuadMesh:
    # Without the vertices that no quad has.
    handle = ctypes.c_void_p(made)
    try:
        sizes = numpy.zeros(2, dtype=numpy.int32)
        LIBRARY.made_mesh_size(handle, address(sizes))
        points = numpy.empty((sizes[0], 3))
        quads = numpy.empty((sizes[1], 4), dtype=numpy.int32)
        LIBRARY.made_mesh_copy(handle, address(points), address(quads))
    finally:
        LIBRARY.made_mesh_free(handle)
    return without_loose(QuadMesh(points, quads.astype(numpy.int64)))


def without_loose(mesh: QuadMesh) -> QuadMesh:
    used = numpy.zeros(len(mesh.points), dtype=bool)
    used[mesh.quads] = True
    if used.all():
        return mesh
    return QuadMesh(mesh.points[used], (numpy.cumsum(used) - 1)[mesh.quads])
