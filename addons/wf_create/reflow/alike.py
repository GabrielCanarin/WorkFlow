# The two sides of finished quads that the user mirrors, made alike to the last digit.
import numpy

from ..core.mirror import Plane
from ..services.polylines import point_tree, reflected
from ..services.surface_fit import folded_vertices
from .mates import mates
from .quad_mesh import QuadMesh, median_edge
from .shape import Shape

# As a share of the shortest edge: two points this close to being each other's image are.
_IMAGE = 0.5
# What folds goes back to its own place, with so many rings of quads, and is looked at again.
_ROUNDS, _RINGS = 4, 2
_NO_TRIANGLES = numpy.zeros((0, 3), dtype=numpy.int64)


def exactly_alike(mesh: QuadMesh, plane: Plane, held: numpy.ndarray | None = None) -> QuadMesh:
    # The kept side as it is and the other one its image. A point without an image stays, and so do
    # those that are held.
    number, image = numpy.arange(len(mesh.points)), _images(mesh, plane)
    if held is not None:
        # And none goes where a held one is.
        image = numpy.where(held | held[image], -1, image)
    behind = plane.side * (mesh.points[:, plane.axis] - plane.place) < 0
    points = mesh.points.copy()
    made = (image >= 0) & behind & (image != number)
    points[made] = reflected(mesh.points, plane)[image[made]]
    points[image == number, plane.axis] = plane.place
    return QuadMesh(_without_new_folds(mesh, points), mesh.quads)


def _images(mesh: QuadMesh, plane: Plane) -> numpy.ndarray:
    # For every point the one that is its image, or -1: the nearest where that is clear everywhere.
    # Between small quads, as on a finger, it is not: there the quads lead from one to the next.
    image, away = point_tree(mesh.points).nearest(reflected(mesh.points, plane))
    shortest, number = _shortest_edges(mesh), numpy.arange(len(mesh.points))
    clear = (image[image] == number) & (away < _IMAGE * numpy.minimum(shortest, shortest[image]))
    if clear.all() or plane.axis != 0:
        return numpy.where(clear, image, -1)
    quad = median_edge(mesh)
    led = mates(mesh, Shape(mesh.points, _NO_TRIANGLES, quad, [], plane.place), quad)
    found = numpy.where(led >= 0, led, numpy.where(clear, image, -1))
    return numpy.where((found >= 0) & (found[found] == number), found, -1)


def _shortest_edges(mesh: QuadMesh) -> numpy.ndarray:
    # The one at each point.
    start, end = mesh.quads.ravel(), numpy.roll(mesh.quads, -1, axis=1).ravel()
    lengths = numpy.linalg.norm(mesh.points[start] - mesh.points[end], axis=1)
    shortest = numpy.full(len(mesh.points), numpy.inf)
    for ends in (start, end):
        numpy.minimum.at(shortest, ends, lengths)
    return shortest


def _without_new_folds(mesh: QuadMesh, points: numpy.ndarray) -> numpy.ndarray:
    # Fingers and thin tips fold when their two sides are pulled together.
    before = folded_vertices(mesh.points, mesh.quads)
    for _ in range(_ROUNDS):
        folded = folded_vertices(points, mesh.quads) & ~before
        if not folded.any():
            break
        for _ in range(_RINGS):
            folded[numpy.unique(mesh.quads[folded[mesh.quads].any(axis=1)])] = True
        points[folded] = mesh.points[folded]
    return points
