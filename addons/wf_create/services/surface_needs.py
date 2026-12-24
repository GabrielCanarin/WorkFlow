# How many quads a surface needs, for the ones who do not want to say: the more it bends, the more.
import numpy

from ..core.quads import needed_quads, quad_size
from .surface_lines import surface_curvature
from .surface_mirror import Seam
from .surface_soften import softened
from .surface_topology import Surface, vertex_sum

# In dense quads: the bumps shorter than this are for the normal map.
_WAVE = 4.0
_BLUR = 2


def quads_needed(
    points: numpy.ndarray, triangles: numpy.ndarray, dense_quads: int, seam: Seam
) -> int:
    # For one part of a mesh with mirrors, or the whole of it without any.
    surface = Surface.of(points, triangles)
    area = float(surface.areas.sum())
    quad = quad_size(area, dense_quads)
    waves = numpy.full(len(surface.points), _WAVE * quad)
    soft = surface.moved(softened(surface, waves, seam))
    bend = numpy.abs(surface_curvature(soft, _BLUR).bends).max(axis=1)
    around = vertex_sum(len(points), triangles.ravel(), numpy.repeat(surface.areas / 3, 3)[:, None])
    # A corner turns within one quad, however sharp it is.
    turned = float((around[:, 0] * numpy.minimum(bend, 1 / quad)).sum())
    return needed_quads(turned, area, 2 ** len(seam.planes))
