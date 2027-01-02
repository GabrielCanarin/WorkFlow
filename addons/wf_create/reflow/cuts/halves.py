# What is cut along the mirror is made in one piece, with a row of vertices on the mirror, and
# parted there afterwards: both halves end in the same vertices.
import numpy

from ...core.mirror import Plane
from ...services.surface_grid import Grid
from ...services.surface_mirror import Seam, joined
from ..quad_mesh import QuadMesh, median_edge
from ..rows.made_mesh import without_loose

# In quads: vertices this close to the mirror are on it.
_ON = 1e-3


def below_mirror(mesh: QuadMesh, mirror: Plane) -> numpy.ndarray:
    # Whether each quad is in the lower half.
    return mesh.points[mesh.quads].mean(axis=1)[:, mirror.axis] < mirror.place


def kept_side_twice(mesh: QuadMesh, mirror: Plane) -> QuadMesh:
    # The other side becomes the image of the one that is kept, which the steps before may have
    # worked each in its own way. Without a row on the mirror there is nothing to join them at.
    above = mirror.side * (mesh.points[:, mirror.axis] - mirror.place)
    near = numpy.abs(above) < _ON * median_edge(mesh)
    side = numpy.where(near, 0, numpy.sign(above))[mesh.quads]
    if (side.min(axis=1) * side.max(axis=1) < 0).any():
        return mesh
    kept = mesh.quads[above[mesh.quads].sum(axis=1) > 0]
    # At the bottom of a narrow groove the next column lies on the mirror too, and is not joined.
    on = near & Grid.of(kept, len(mesh.points)).border
    points = mesh.points.copy()
    points[on, mirror.axis] = mirror.place
    return without_loose(QuadMesh(*joined(points, kept, Seam([mirror], on[:, None]))))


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
