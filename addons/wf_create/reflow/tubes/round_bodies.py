# The parts of the body that turn round an axis laid again, then its tubes and its caps.
import numpy

from ..quad_mesh import QuadMesh
from ..shape import Shape
from .bodies import laid_bodies
from .caps import with_calm_caps
from .even_tubes import with_even_tubes
from .profiles import Part

# In quads, how high a row is: when all together would pass the count that was asked for, higher
# from the start, but no more than this.
_USUAL, _LOWEST, _HIGHEST = 0.97, 0.95, 1.25


def with_round_bodies(shape: Shape, body: QuadMesh, in_tubes: int, count: int) -> QuadMesh:
    # in_tubes: how many quads the thin tubes have. count: how many are asked for in all.
    together = len(body.quads) + in_tubes
    high = float(numpy.clip(_USUAL * together / count, _LOWEST, _HIGHEST))
    part = Part(shape.points, shape.triangles, shape.quad, shape.size, shape.guides)
    mesh = laid_bodies(part, body, high)
    return with_calm_caps(part, with_even_tubes(part, mesh))
