# Lays the engine's quads on the original surface: every vertex goes to the nearest point of it,
# and the quads that folded, there or in the engine, are opened again.
import numpy
from mathutils.bvhtree import BVHTree

# Rounds spent opening folds along the surface, then letting go of it: in a tight crease the
# nearest point keeps pulling both sides of a quad onto the same wall.
_SLIDE_ROUNDS = 8
_RELEASE_ROUNDS = 12
_UNFOLD_STEP = 0.6
# An edge this many times longer than the median means a vertex the engine threw away.
_STRAY_EDGE = 4.0
_STRAY_ROUNDS = 6


def surface_tree(points: numpy.ndarray, triangles: numpy.ndarray) -> BVHTree:
    return BVHTree.FromPolygons(points.tolist(), triangles.tolist(), all_triangles=True)


def fit_quads(vertices: numpy.ndarray, quads: numpy.ndarray, surface: BVHTree) -> numpy.ndarray:
    edges = _edges(quads)
    points = _on_surface(_without_strays(vertices, edges), surface)
    for attempt in range(_SLIDE_ROUNDS + _RELEASE_ROUNDS):
        moving = _around(folded_vertices(points, quads), edges)
        if not moving.any():
            break
        shift = _neighbour_mean(points, edges)[moving] - points[moving]
        moved = points[moving] + _UNFOLD_STEP * shift
        points = points.copy()
        points[moving] = _on_surface(moved, surface) if attempt < _SLIDE_ROUNDS else moved
    return points


def folded_vertices(points: numpy.ndarray, quads: numpy.ndarray) -> numpy.ndarray:
    # The vertices of quads with a corner that turns against the quad itself.
    corners = points[quads]
    normals = numpy.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])
    after = numpy.roll(corners, -1, axis=1) - corners
    before = numpy.roll(corners, 1, axis=1) - corners
    turns = (numpy.cross(after, before) * normals[:, None]).sum(axis=2)
    folded = numpy.zeros(len(points), dtype=bool)
    folded[quads[(turns <= 0).any(axis=1)]] = True
    return folded


def _edges(quads: numpy.ndarray) -> numpy.ndarray:
    pairs = numpy.stack((quads, numpy.roll(quads, -1, axis=1)), axis=2).reshape(-1, 2)
    return numpy.unique(numpy.sort(pairs, axis=1), axis=0)


def _around(chosen: numpy.ndarray, edges: numpy.ndarray) -> numpy.ndarray:
    grown = chosen.copy()
    grown[edges[chosen[edges].any(axis=1)]] = True
    return grown


def _neighbour_mean(points: numpy.ndarray, edges: numpy.ndarray) -> numpy.ndarray:
    first, second = edges[:, 0], edges[:, 1]
    count = len(points)
    degree = numpy.bincount(first, minlength=count) + numpy.bincount(second, minlength=count)
    total = [
        numpy.bincount(first, points[second, axis], count)
        + numpy.bincount(second, points[first, axis], count)
        for axis in range(3)
    ]
    return numpy.stack(total, axis=1) / numpy.maximum(degree, 1)[:, None]


def _on_surface(points: numpy.ndarray, surface: BVHTree) -> numpy.ndarray:
    nearest = [surface.find_nearest(point)[0] for point in points.tolist()]
    return numpy.array(nearest, dtype=numpy.float64).reshape(-1, 3)


def _without_strays(points: numpy.ndarray, edges: numpy.ndarray) -> numpy.ndarray:
    for _ in range(_STRAY_ROUNDS):
        lengths = numpy.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
        long = lengths > _STRAY_EDGE * numpy.median(lengths)
        if not long.any():
            break
        stray = numpy.zeros(len(points), dtype=bool)
        stray[edges[long]] = True
        points = numpy.where(stray[:, None], _neighbour_mean(points, edges), points)
    return points
