# How many quads a surface needs, for the ones who do not want to say: the more it bends, the more.
import bpy
import numpy

from ..core.quads import kept_quads, needed_quads, quad_size
from .surface_lines import surface_curvature
from .surface_mirror import Seam
from .surface_prep import PLAIN_COPY, reduced
from .surface_soften import softened
from .surface_topology import Surface, vertex_sum

# In dense quads: the bumps shorter than this are for the normal map.
_WAVE = 4.0
_BLUR = 2


def needed_by(
    points: numpy.ndarray, triangles: numpy.ndarray, dense_quads: int, scene: bpy.types.Scene
) -> int:
    # Of a mesh as it was given, not cleaned yet.
    copy = reduced(points, triangles, PLAIN_COPY, scene)
    return quads_needed(*copy, dense_quads, Seam.of(*copy, []))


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


def quads_beside(
    points: numpy.ndarray,
    triangles: numpy.ndarray,
    near: numpy.ndarray,
    dense_quads: int,
    needed: int,
) -> int:
    # With the ones for the rings beside the lines the user drew. `near` is how near each vertex is
    # to one, or nothing.
    if not len(near):
        return needed
    areas = Surface.of(points, triangles).areas
    share = float((areas * near[triangles].mean(axis=1)).sum() / areas.sum())
    return kept_quads(share, dense_quads, needed)
