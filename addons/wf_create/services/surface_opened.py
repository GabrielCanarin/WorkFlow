# The last look at the quads: where some are still folded, a wider and wider patch around them is
# laid out again as evenly as it goes, and put back on the surface as far as it stays open.
import numpy
from mathutils.bvhtree import BVHTree

from .surface_fit import Hold, folded_vertices, unheld
from .surface_topology import (
    connected_labels,
    grown,
    neighbour_mean,
    quad_edges,
    surface_edges,
)

# How many rings around a fold are laid out again, wider each time, in how many rounds and steps so
# large.
_RINGS, _ROUNDS, _STEP = (1, 2, 3, 4, 6), 60, 0.6
# How far of the way back to the surface each patch is tried.
_BACK = (1.0, 0.5, 0.0)
# In quads: a place farther than this has no surface of its own to go back to, and a patch that goes
# farther than the second has left the end of a wall behind.
_FAR, _ASTRAY = 2.0, 1.5


def opened(
    points: numpy.ndarray, quads: numpy.ndarray, walls: BVHTree, hold: Hold = unheld
) -> numpy.ndarray:
    edges, given = quad_edges(quads), points
    border = numpy.zeros(len(points), dtype=bool)
    border[surface_edges(quads).border] = True
    lengths = numpy.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    quad = float(numpy.median(lengths))
    for rings in _RINGS:
        folded = folded_vertices(points, quads)
        if not folded.any():
            break
        moving = grown(folded, edges, rings) & ~border
        even = _evened(points, edges, moving, hold)
        back = _way_back(even, moving, walls, _FAR * quad)
        inner = edges[moving[edges].all(axis=1)]
        patch = connected_labels(len(points), inner[:, 0], inner[:, 1])
        for share in _BACK:
            tried = hold(even + share * back)
            now, then = (
                numpy.bincount(patch, folded_vertices(places, quads) & moving, len(points))
                for places in (tried, points)
            )
            astray = numpy.linalg.norm(tried - given, axis=1) > _ASTRAY * quad
            better = (now < then) & (numpy.bincount(patch, astray, len(points)) == 0)
            points = numpy.where((better[patch] & moving)[:, None], tried, points)
    return points


def _evened(
    points: numpy.ndarray, edges: numpy.ndarray, moving: numpy.ndarray, hold: Hold
) -> numpy.ndarray:
    even = points.copy()
    for _ in range(_ROUNDS):
        even[moving] += _STEP * (neighbour_mean(even, edges)[moving] - even[moving])
        even = hold(even)
    return even


def _way_back(
    points: numpy.ndarray, moving: numpy.ndarray, walls: BVHTree, far: float
) -> numpy.ndarray:
    back = numpy.zeros_like(points)
    for vertex in numpy.flatnonzero(moving).tolist():
        place, _, _, away = walls.find_nearest(points[vertex].tolist())
        if away < far:
            back[vertex] = numpy.array(place) - points[vertex]
    return back
