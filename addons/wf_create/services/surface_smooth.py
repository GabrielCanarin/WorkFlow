# Takes the small bumps out of the finished quads without shrinking them: every round moves the
# vertices towards their neighbours and then a little further back.
import numpy

from .surface_squares import edge_vertices
from .surface_topology import neighbour_mean, quad_edges

_IN, _OUT = 0.5, -0.53
_MOST_ROUNDS = 10


def smoothed_quads(points: numpy.ndarray, quads: numpy.ndarray, share: float) -> numpy.ndarray:
    # From 0 to 1.
    rounds = round(share * _MOST_ROUNDS)
    if not rounds:
        return points
    held, sliding, _ = edge_vertices(points, quads)
    pairs = quad_edges(quads)
    fixed = numpy.concatenate((held, sliding))
    smooth = points
    for step in (_IN, _OUT) * rounds:
        smooth = smooth + step * (neighbour_mean(smooth, pairs) - smooth)
        smooth[fixed] = points[fixed]
    return smooth
