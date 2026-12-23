# Lays the engine's quads on the original surface: every vertex goes to the nearest point of the
# wall that faces its way, and the quads that folded, there or in the engine, are opened again.
from collections.abc import Callable

import numpy
from mathutils.bvhtree import BVHTree

from .surface_flow import nearest_facing
from .surface_squares import squared_up
from .surface_topology import connected_labels, cross, grown, neighbour_mean, unit, vertex_sum
from .surface_tracks import Riders

# Rounds spent opening folds along the surface, then letting go of it: in a tight crease the
# nearest point keeps pulling both sides of a quad onto the same wall.
_SLIDE_ROUNDS, _HELD_ROUNDS = 8, 3
_RELEASE_ROUNDS = 12
_UNFOLD_STEP = 0.6
# An edge this many times longer than the median means a vertex the engine threw away.
_STRAY_EDGE = 4.0
_STRAY_ROUNDS = 6
# The plane and the surface pull a vertex of the seam in turns until it lies on both.
_SEAM_ROUNDS = 4

# Puts the vertices that are not free where they belong.
Hold = Callable[[numpy.ndarray], numpy.ndarray]


def _free(points: numpy.ndarray) -> numpy.ndarray:
    return points


def fit_quads(
    vertices: numpy.ndarray,
    quads: numpy.ndarray,
    surface: BVHTree,
    hold: Hold = _free,
    riders: Riders | None = None,
) -> numpy.ndarray:
    # `riders` are the vertices on a crease, which stay on it unless their quads fold there.
    riders = riders or Riders.none()
    keep = hold

    def hold(moved: numpy.ndarray) -> numpy.ndarray:
        return keep(riders.hold(moved))

    edges = _edges(quads)
    points = _without_strays(vertices, edges)
    reach = float(numpy.median(_lengths(points, edges)))
    everything = numpy.ones(len(points), dtype=bool)
    laid = _on_surface(points, everything, quads, surface, reach)
    points = hold(laid)
    for _ in range(_SEAM_ROUNDS):
        pulled = (points != laid).any(axis=1)
        if not pulled.any():
            break
        laid = _on_surface(points, pulled, quads, surface, reach)
        points = hold(laid)
    points = squared_up(
        points, quads, lambda moved: hold(_on_surface(moved, everything, quads, surface, reach))
    )
    for attempt in range(_SLIDE_ROUNDS + _RELEASE_ROUNDS):
        moving = grown(folded_vertices(points, quads), edges)
        if not moving.any():
            break
        shift = neighbour_mean(points, edges)[moving] - points[moving]
        points = points.copy()
        points[moving] += _UNFOLD_STEP * shift
        if attempt >= _HELD_ROUNDS:
            riders.release(moving)
        if attempt < _SLIDE_ROUNDS:
            points = _on_surface(points, moving, quads, surface, reach)
        points = hold(points)
    return points


def without_crumbs(
    points: numpy.ndarray, quads: numpy.ndarray
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Where a wire is thinner than a quad the engine can leave loose bits of it behind.
    edges = _edges(quads)
    part = connected_labels(len(points), edges[:, 0], edges[:, 1])
    low, high = numpy.full_like(points, numpy.inf), numpy.full_like(points, -numpy.inf)
    numpy.minimum.at(low, part, points)
    numpy.maximum.at(high, part, points)
    quad = numpy.median(_lengths(points, edges))
    kept = numpy.linalg.norm(high[part] - low[part], axis=1) > quad
    renamed = numpy.cumsum(kept) - 1
    return points[kept], renamed[quads[kept[quads[:, 0]]]]


def quad_vertex_normals(points: numpy.ndarray, quads: numpy.ndarray) -> numpy.ndarray:
    corners = points[quads]
    normals = cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])
    return unit(vertex_sum(len(points), quads.ravel(), numpy.repeat(normals, 4, axis=0)))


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


def _lengths(points: numpy.ndarray, edges: numpy.ndarray) -> numpy.ndarray:
    return numpy.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)


def _on_surface(
    points: numpy.ndarray,
    moving: numpy.ndarray,
    quads: numpy.ndarray,
    surface: BVHTree,
    reach: float,
) -> numpy.ndarray:
    facing = quad_vertex_normals(points, quads)[moving]
    laid = points.copy()
    laid[moving] = [
        nearest_facing(surface, place, ahead, reach)[0]
        for place, ahead in zip(points[moving].tolist(), facing.tolist(), strict=True)
    ]
    return laid


def _without_strays(points: numpy.ndarray, edges: numpy.ndarray) -> numpy.ndarray:
    for _ in range(_STRAY_ROUNDS):
        lengths = _lengths(points, edges)
        long = lengths > _STRAY_EDGE * numpy.median(lengths)
        if not long.any():
            break
        stray = numpy.zeros(len(points), dtype=bool)
        stray[edges[long]] = True
        points = numpy.where(stray[:, None], neighbour_mean(points, edges), points)
    return points
