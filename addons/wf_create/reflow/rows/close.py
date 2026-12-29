# What is wrong with a mesh before anything else is done to it: openings the shape does not have
# and walls that go through each other. The steps after this one keep apart what is apart.
import numpy

from ..quad_mesh import QuadMesh, edge_uses
from ..shape import Shape, Surface
from .mended import mended
from .mouths import without_openings


def closed(shape: Shape, mesh: QuadMesh) -> QuadMesh:
    mesh = without_openings(mesh, borders_of(shape), shape.quad, shape.nearest)
    return mended(mesh, shape.walls, shape.quad)


def borders_of(shape: Shape | Surface) -> numpy.ndarray:
    # The points on the borders of the shape itself. None on a closed one.
    edges, uses = edge_uses(shape.triangles)
    return shape.points[numpy.unique(edges[uses == 1])]
