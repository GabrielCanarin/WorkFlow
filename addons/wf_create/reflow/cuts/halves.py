# What is cut along the mirror is made in one piece, with a row of vertices on the mirror, and
# parted there afterwards: both halves end in the same vertices.
import numpy

from ...core.mirror import Plane
from ..quad_mesh import QuadMesh, median_edge

# In quads: vertices this close to the mirror are on it.
_ON = 1e-3


def below_mirror(mesh: QuadMesh, mirror: Plane) -> numpy.ndarray:
    # Whether each quad is in the lower half.
    return mesh.points[mesh.quads].mean(axis=1)[:, mirror.axis] < mirror.place


def parted(mesh: QuadMesh, mirror: Plane) -> QuadMesh:
    # A quad that stands on the mirror with two corners has one in each half: those become one.
    points, names = mesh.points.copy(), numpy.arange(len(mesh.points))
    away = points[:, mirror.axis] - mirror.place
    side = numpy.where(numpy.abs(away) < _ON * median_edge(mesh), 0, numpy.sign(away))[mesh.quads]
    gone = numpy.zeros(len(mesh.quads), dtype=bool)
    for first in (0, 1):
        over = side[:, first] * side[:, first + 2] < 0
        over &= (side[:, first + 1] == 0) & (side[:, (first + 3) % 4] == 0)
        kept, other = mesh.quads[over][:, [first, first + 2]].T
        points[kept] = (points[kept] + points[other]) / 2
        points[kept, mirror.axis] = mirror.place
        names[other] = kept
        gone |= over
    return QuadMesh(points, names[mesh.quads[~gone]])
