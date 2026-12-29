# The strip of quads that winds through all of a mesh broken into rows: small patches round
# irregular vertices are filled again so that the rows join otherwise, both sides alike.
import ctypes

import numpy

from ...services.polylines import Line
from ..mates import mates
from ..native import LIBRARY, address, as_doubles, as_indices
from ..quad_mesh import QuadMesh, median_edge
from ..shape import Shape
from .guide_places import evenly
from .made_mesh import taken, without_loose
from .mended import mended
from .weave import Weave

# In quads: the step between the places of a guide.
_STEP = 0.25


def rejoined(shape: Shape, mesh: QuadMesh) -> QuadMesh:
    mesh = without_loose(mesh)
    quad = median_edge(mesh)
    weave = Weave(shape.points, shape.triangles, quad)
    guides = [evenly(Line(line.points / quad, line.closed), _STEP) for line in shape.guides]
    empty = numpy.zeros((0, 3))
    points, quads = as_doubles(mesh.points / quad), as_indices(mesh.quads)
    places = as_doubles(numpy.concatenate((empty, *(guide.points for guide in guides))))
    ways = as_doubles(numpy.concatenate((empty, *(guide.ways for guide in guides))))
    made = LIBRARY.rejoined_mesh(
        weave.shape,
        len(points),
        address(points),
        len(quads),
        address(quads),
        address(as_indices(mates(mesh, shape, quad))),
        ctypes.c_double((shape.mirror or 0) / quad),
        len(places),
        address(places),
        address(ways),
    )
    woven = taken(made)
    return mended(QuadMesh(woven.points * quad, woven.quads), shape.walls, quad)
