# Areas that hold more irregular vertices than they need are laid again with fewer.
import ctypes

import numpy

from ..native import LIBRARY, THREADS, address, as_doubles, as_indices
from ..quad_mesh import QuadMesh, median_edge
from ..rows.guide_places import evenly
from ..rows.made_mesh import taken, without_loose
from ..shape import Shape

# In quads: the step between the places of a guide.
_STEP = 0.15


class _Task(ctypes.Structure):
    _fields_ = (
        ("quad", ctypes.c_double),
        ("triangle_count", ctypes.c_int),
        ("points", ctypes.c_void_p),
        ("triangles", ctypes.c_void_p),
        ("guide_count", ctypes.c_int),
        ("guide_places", ctypes.c_void_p),
        ("guide_ways", ctypes.c_void_p),
        ("guide_owners", ctypes.c_void_p),
        ("mirror", ctypes.c_double),
        ("unlike_count", ctypes.c_int),
        ("unlike", ctypes.c_void_p),
    )


def with_fewer_irregular(shape: Shape, mesh: QuadMesh) -> QuadMesh:
    # The mesh itself where no area is worth it.
    mesh_given = mesh
    mesh = without_loose(mesh)
    if not len(mesh.quads):
        return mesh_given
    quad = median_edge(mesh)
    nothing = numpy.zeros((0, 3))
    guides = [evenly(line, _STEP * quad) for line in shape.guides]
    counts = [len(guide.points) for guide in guides]
    unlike = nothing if shape.unlike is None else shape.unlike
    given = {
        "points": as_doubles(shape.points),
        "triangles": as_indices(shape.triangles),
        "guide_places": as_doubles(numpy.concatenate([nothing, *(g.points for g in guides)])),
        "guide_ways": as_doubles(numpy.concatenate([nothing, *(g.ways for g in guides)])),
        "guide_owners": as_indices(numpy.repeat(numpy.arange(len(guides)), counts)),
        "unlike": as_doubles(unlike),
    }
    task = _Task(
        quad=quad,
        triangle_count=len(shape.triangles),
        guide_count=sum(counts),
        mirror=numpy.nan if shape.mirror is None else shape.mirror,
        unlike_count=len(unlike),
        **{name: address(array) for name, array in given.items()},
    )
    points, quads = as_doubles(mesh.points), as_indices(mesh.quads)
    made = LIBRARY.polished_mesh(
        ctypes.byref(task),
        len(points),
        address(points),
        len(quads),
        address(quads),
        THREADS,
    )
    return taken(made) if made else mesh_given
