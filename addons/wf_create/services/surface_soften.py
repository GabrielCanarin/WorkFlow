# Takes out of a surface every bump too short for the quads to follow, as an artist does before the
# first row is drawn: the wide shape stays, and the detail comes back once the quads are there.
import numpy

from .surface_mirror import Seam, joined
from .surface_topology import Surface, vertex_sum

_ROUNDS, _ENOUGH = 400, 1e-4
# In an even mesh the steps from a vertex to its six neighbours add up to this many squares of an
# edge for each unit the surface bends.
_BEND_OF_SIX = 1.5


def softened(surface: Surface, waves: numpy.ndarray, seam: Seam | None = None) -> numpy.ndarray:
    # `waves` is, at each vertex, the length from one bump to the next below which they go.
    count, whole = len(surface.points), surface
    if seam is not None and seam.planes:
        # With its reflections the surface goes on past the seam. Its own vertices come first.
        together = numpy.column_stack((surface.points, waves))
        both, triangles = joined(together, surface.triangles, seam)
        whole, waves = Surface.of(both[:, :3], triangles), both[:, 3]
    points, pairs = whole.points, whole.edges.pairs
    first, second = pairs.T
    neighbours = numpy.bincount(pairs.ravel(), minlength=len(points))[:, None]
    # Loose triangles share no edge: there is nothing to even out.
    if not len(pairs):
        return surface.points
    edge = numpy.linalg.norm(points[first] - points[second], axis=1).mean()
    stiffness = (waves[:, None] / (2 * numpy.pi)) ** 4 / (_BEND_OF_SIX * edge**2) ** 2
    free = numpy.ones((len(points), 1))
    free[whole.edges.border] = 0

    def bend(values: numpy.ndarray) -> numpy.ndarray:
        total = vertex_sum(len(values), first, values[second])
        return total + vertex_sum(len(values), second, values[first]) - neighbours * values

    def stiff(values: numpy.ndarray) -> numpy.ndarray:
        return free * bend(stiffness * bend(values))

    # Conjugate gradients on how far each vertex goes.
    moved = numpy.zeros_like(points)
    left_over = -stiff(points)
    direction, size = left_over, (left_over**2).sum()
    enough = _ENOUGH**2 * size
    for _ in range(_ROUNDS):
        if size <= enough:
            break
        pushed = direction + stiff(direction)
        amount = size / (direction * pushed).sum()
        moved = moved + amount * direction
        left_over = left_over - amount * pushed
        following = (left_over**2).sum()
        direction, size = left_over + following / size * direction, following
    return (points + moved)[:count]
