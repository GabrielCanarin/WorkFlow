# The parts that the cuts divide a mesh into, over the mesh as it is. What is made of a mirrored
# mesh has the kept side twice, so it is divided that way too, and then laid on the other side.
from collections.abc import Sequence

import numpy

from ..core.mirror import Plane
from .cut_sides import Cut
from .flow_cuts import mesh_to_cut
from .polylines import above_mirror
from .sections import Divided
from .surface_topology import triangle_tree


def shown_parts(
    points: numpy.ndarray,
    triangles: numpy.ndarray,
    cuts: Sequence[Cut],
    mirrors: Sequence[Plane],
    count: int,
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    # The points, the triangles and by triangle the number of its part. All are 0 where no cut goes
    # through. count: how many quads all of it gets.
    mirror = next(iter(mirrors), None)
    divided = Divided.of(*mesh_to_cut(points, triangles, mirrors), cuts, mirror, count)
    if divided is None:
        return points, triangles, numpy.zeros(len(triangles), dtype=int)
    laid = divided.points
    if mirrors:
        beyond = numpy.any([above_mirror(laid, plane) < 0 for plane in mirrors], axis=0)
        laid[beyond] = triangle_tree(points, triangles).nearest(laid[beyond])[0]
    return laid, divided.triangles, divided.shades()[divided.own]
