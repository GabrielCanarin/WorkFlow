# Designs the flow the quads follow: creases and corners become edges, rings keep the loops closed
# and the rest runs along the bends of the surface. It is drawn on a softened copy, because every
# dent smaller than a quad would only add irregular vertices, and carried back at the end.
from dataclasses import dataclass

import numpy
from mathutils.bvhtree import BVHTree

from ..core.quads import quad_size
from .polylines import Line, smoothed
from .surface_chains import lay_lines
from .surface_field import irregular_vertices, quad_directions
from .surface_lines import crease_lines, surface_curvature
from .surface_rings import closed_rings
from .surface_topology import Surface, neighbour_mean

_SOFTENING = 8
_CARRIED_BLUR = 3
# Two walls of a thin sheet are told apart by the way they face.
_SAME_SIDE, _WALL_REACH = 0.2, 0.8


@dataclass(frozen=True)
class Flow:
    # The softened surface with the lines laid on it, the triangles beside each edge the quads must
    # follow (convex or not, triangle, corner) and the direction of the quads on each triangle.
    points: numpy.ndarray
    sharp: numpy.ndarray
    directions: numpy.ndarray


def design_flow(points: numpy.ndarray, triangles: numpy.ndarray, target_quads: int) -> Flow:
    surface = Surface.of(points, triangles)
    quad = quad_size(float(surface.areas.sum()), target_quads)
    soft = surface.moved(softened(surface))
    lines = [
        smoothed(Line(carried(line.points, surface, soft.points), line.closed), _CARRIED_BLUR)
        for line in crease_lines(surface, quad)
    ]
    nothing = numpy.zeros((0, 2), dtype=numpy.int64)
    bends = surface_curvature(soft)
    directions = quad_directions(soft, bends, lines, nothing, quad)
    irregular = irregular_vertices(soft, directions)
    lines += closed_rings(soft, directions, irregular, lines, quad)

    laid, hard = lay_lines(soft, lines)
    directions = quad_directions(laid, bends, lines, hard, quad)
    return Flow(laid.points, _sharp_sides(laid, hard), directions)


def carried_back(
    vertices: numpy.ndarray,
    facing: numpy.ndarray,
    points: numpy.ndarray,
    triangles: numpy.ndarray,
    target_quads: int,
) -> numpy.ndarray:
    # From the softened surface to the same place of the one it came from.
    surface = Surface.of(points, triangles)
    soft = surface.moved(softened(surface))
    quad = quad_size(float(surface.areas.sum()), target_quads)
    return carried(vertices, soft, points, facing, _WALL_REACH * quad)


def softened(surface: Surface) -> numpy.ndarray:
    soft, border = surface.points, surface.edges.border
    for _ in range(_SOFTENING):
        eased = 0.5 * (soft + neighbour_mean(soft, surface.edges.pairs))
        eased[border] = surface.points[border]
        soft = eased
    return soft


def carried(
    places: numpy.ndarray,
    source: Surface,
    target: numpy.ndarray,
    facing: numpy.ndarray | None = None,
    reach: float = 0.0,
) -> numpy.ndarray:
    # Places on a surface go to the same spot of it once its points are the target's.
    if not len(places):
        return places
    tree = source.tree()
    hits = [
        nearest_facing(tree, place, None if facing is None else facing[index].tolist(), reach)
        for index, place in enumerate(places.tolist())
    ]
    corners = source.triangles[[face for _, _, face, _ in hits]]
    a, b, c = (source.points[corners[:, corner]] for corner in range(3))
    one, other, inside = b - a, c - a, numpy.array([place for place, _, _, _ in hits]) - a
    aa, ab, bb = (one * one).sum(axis=1), (one * other).sum(axis=1), (other * other).sum(axis=1)
    pa, pb = (inside * one).sum(axis=1), (inside * other).sum(axis=1)
    area = aa * bb - ab * ab + 1e-30
    second = numpy.clip((bb * pa - ab * pb) / area, 0, 1)
    third = numpy.clip((aa * pb - ab * pa) / area, 0, 1)
    whole = numpy.maximum(second + third, 1)
    shares = numpy.stack((1 - (second + third) / whole, second / whole, third / whole), axis=1)
    return (target[corners] * shares[:, :, None]).sum(axis=1)


def nearest_facing(
    surface: BVHTree, place: list[float], facing: list[float] | None, reach: float
) -> tuple:
    # The nearest hit of the surface, on the wall that faces the same way when there is one.
    hit = surface.find_nearest(place)
    if facing is None or hit[1].dot(facing) > _SAME_SIDE:
        return hit
    beside = [
        other
        for other in surface.find_nearest_range(place, reach)
        if other[1].dot(facing) > _SAME_SIDE
    ]
    return min(beside, key=lambda other: other[3], default=hit)


def _sharp_sides(surface: Surface, hard: numpy.ndarray) -> numpy.ndarray:
    edges, middles, count = surface.edges, surface.middles(), len(surface.points)
    chosen = numpy.isin(
        edges.pairs[:, 0] * count + edges.pairs[:, 1], hard[:, 0] * count + hard[:, 1]
    )
    left, right = edges.left[chosen], edges.right[chosen]
    convex = ((middles[right] - middles[left]) * surface.normals[left]).sum(axis=1) < 0
    border = numpy.ones(len(edges.border_face), dtype=bool)
    kinds = numpy.concatenate((convex, convex, border)).astype(numpy.int64)
    faces = numpy.concatenate((left, right, edges.border_face))
    corners = numpy.concatenate(
        (edges.left_corner[chosen], edges.right_corner[chosen], edges.border_corner)
    )
    return numpy.stack((kinds, faces, corners), axis=1)
