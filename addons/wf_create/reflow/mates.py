# For every vertex the one that is its equal on the other side of a shape whose two sides are alike.
import ctypes

import numpy

from ..services.polylines import point_tree
from .native import LIBRARY, address, as_doubles, as_indices
from .quad_mesh import QuadMesh
from .shape import Shape

# In quads: how far apart two mates may lie, and how far round a place without an equal none are
# looked for.
_REACH = 2.5
_ROUND_UNLIKE = 3.0
# Farther than any quad may be to begin with.
_BARRED = 9.0


def mates(mesh: QuadMesh, shape: Shape, quad: float, tries: int = 12) -> numpy.ndarray:
    # -1 for a vertex without a mate. `tries`: how many beginnings are laid.
    points, quads = mesh.points, mesh.quads
    if shape.mirror is None:
        return numpy.full(len(points), -1)
    mirrored = shape.mirrored(points)
    middles = points[quads].mean(axis=1)
    barred = _barred(middles, shape, quad)
    nearest, away = point_tree(middles).nearest(mirrored[quads].mean(axis=1))
    away = away / quad
    away[barred | barred[nearest]] = _BARRED
    found = numpy.empty(len(points), dtype=numpy.int32)
    given = [
        as_indices(quads),
        barred.astype(numpy.int8),
        as_indices(nearest),
        as_doubles(away),
        as_indices(numpy.argsort(away)),
    ]
    places = as_doubles(points), as_doubles(mirrored)
    LIBRARY.mates_of(
        len(points),
        *map(address, places),
        len(quads),
        *map(address, given),
        ctypes.c_double(quad),
        ctypes.c_double(_REACH),
        tries,
        address(found),
    )
    return found.astype(numpy.int64)


def _barred(middles: numpy.ndarray, shape: Shape, quad: float) -> numpy.ndarray:
    if shape.unlike is None or not len(shape.unlike):
        return numpy.zeros(len(middles), dtype=bool)
    unlike = point_tree(shape.unlike)
    away = [unlike.nearest(places)[1] for places in (middles, shape.mirrored(middles))]
    return numpy.minimum(*away) < _ROUND_UNLIKE * quad
