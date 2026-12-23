# Designs the flow the quads follow: creases and corners become edges, rings keep the loops closed
# and the rest runs along the bends of the surface. It is drawn on a softened copy, because every
# dent smaller than a quad would only add irregular vertices, and carried back at the end.
from collections.abc import Sequence
from dataclasses import dataclass

import numpy
from mathutils.bvhtree import BVHTree

from ..core.mirror import Plane
from ..core.quads import quad_size
from ..core.tuning import Tuning, crease_bar
from .polylines import Line, smoothed
from .surface_bends import Curvature, crease_curvature, surface_curvature
from .surface_chains import lay_lines
from .surface_drawn import drawn_on_part, guides
from .surface_field import irregular_vertices, quad_directions
from .surface_lines import crease_lines
from .surface_mirror import Seam, joined
from .surface_rings import closed_rings
from .surface_split import split_long_edges
from .surface_topology import Surface, neighbour_mean

_SOFTENING = 8
_CARRIED_BLUR = 3
# How much larger, as a power of e, one quad may be than the one beside it.
_GROWTH, _GROWTH_ROUNDS, _SETTLED = 0.2, 100, 1e-3
# In quads: a longer one hides how the surface bends along it.
_LONGEST_EDGE = 1.5
# How far the sizes are evened out, in quads.
_EVEN = 1.0
# The engine is asked for less difference than it should make: the flow brings the rest, and quads
# between two close lines slant when the sizes on their two sides disagree.
_SIZE_PUSH = 0.6
# Two walls of a thin sheet are told apart by the way they face.
_SAME_SIDE, _WALL_REACH = 0.2, 0.8


@dataclass(frozen=True)
class Flow:
    # The softened surface with the lines laid on it, the triangles beside each edge the quads must
    # follow (convex or not, triangle, corner) and the direction of the quads on each triangle.
    points: numpy.ndarray
    sharp: numpy.ndarray
    directions: numpy.ndarray
    # The side to ask for at each vertex, where the mean one is 1. Empty when all are alike.
    sizes: numpy.ndarray


def design_flow(  # noqa: PLR0913 - the surface and what the user asked for
    points: numpy.ndarray,
    triangles: numpy.ndarray,
    target_quads: int,
    planes: Sequence[Plane] = (),
    sizes: numpy.ndarray | None = None,
    *,
    detailed: Surface | None = None,
    drawn: Sequence[Line] = (),
    tuning: Tuning | None = None,
) -> Flow:
    # `detailed` is the mesh before the engine rounded its creases and `drawn` are lines of the
    # user, anywhere beside the whole mesh.
    tuning = tuning or Tuning()
    surface, seam = Surface.of(points, triangles), Seam.of(points, triangles, planes)
    quad = quad_size(float(surface.areas.sum()), target_quads)
    if sizes is not None:
        sizes = _gradual(sizes, surface, quad)
    soft = surface.moved(softened(surface, seam))
    creases = _laid(part_creases(detailed or surface, planes, quad, [tuning.creases])[0], surface)
    drawn = _laid(drawn_on_part(drawn, planes), surface)
    lines = _on_soft(guides(drawn, creases, planes, quad), surface, soft)
    nothing = numpy.zeros((0, 2), dtype=numpy.int64)
    bends = _of_part(surface_curvature(_whole(soft, seam)), soft)
    directions = quad_directions(soft, bends, lines, nothing, quad, sizes=sizes)
    irregular = irregular_vertices(soft, directions)
    lines += closed_rings(soft, directions, irregular, lines, quad)

    laid, hard = lay_lines(soft, lines)
    laid = laid.moved(seam.hold(laid.points))
    directions = quad_directions(laid, bends, lines, hard, quad, sizes=sizes)
    asked = numpy.zeros(0) if sizes is None else sizes**_SIZE_PUSH
    return Flow(laid.points, _sharp_sides(laid, hard), directions, asked)


def part_creases(
    surface: Surface, planes: Sequence[Plane], quad: float, shares: Sequence[float]
) -> list[list[Line]]:
    # The creases the quads follow at each of the settings.
    surface = split_long_edges(surface, _LONGEST_EDGE * quad)
    seam = Seam.of(surface.points, surface.triangles, planes)
    curvature = _of_part(crease_curvature(_whole(surface, seam), quad), surface)
    beside = numpy.flatnonzero(seam.on.any(axis=1))
    bars = [crease_bar(share) for share in shares]
    return [
        [] if bar is None else crease_lines(surface, curvature, quad, beside, bar=bar)
        for bar in bars
    ]


def _laid(lines: Sequence[Line], surface: Surface) -> list[Line]:
    # They were found or drawn on the mesh before it was thinned.
    if not lines:
        return []
    tree = surface.tree()
    return [
        Line(
            numpy.array([tree.find_nearest(place)[0][:] for place in line.points.tolist()]),
            line.closed,
        )
        for line in lines
    ]


def _on_soft(lines: list[Line], surface: Surface, soft: Surface) -> list[Line]:
    if not lines:
        return []
    # All at once: getting the surface ready to be searched is what takes long.
    places = carried(numpy.concatenate([line.points for line in lines]), surface, soft.points)
    ends = numpy.cumsum([len(line.points) for line in lines])[:-1]
    return [
        smoothed(Line(moved, line.closed), _CARRIED_BLUR)
        for line, moved in zip(lines, numpy.split(places, ends), strict=True)
    ]


def _gradual(sizes: numpy.ndarray, surface: Surface, quad: float) -> numpy.ndarray:
    # Small quads keep their size and the others grow away from them, so that a corner narrower
    # than a quad still gets the small ones it asks for.
    first, second = surface.edges.pairs.T
    edges = numpy.linalg.norm(surface.points[first] - surface.points[second], axis=1)
    growth, room = numpy.log(sizes), _GROWTH * edges / quad
    for _ in range(_GROWTH_ROUNDS):
        before = growth.copy()
        numpy.minimum.at(growth, first, before[second] + room)
        numpy.minimum.at(growth, second, before[first] + room)
        if numpy.abs(growth - before).max() < _SETTLED:
            break
    growth = growth[:, None]
    for _ in range(int(2 * (_EVEN * quad / edges.mean()) ** 2) + 1):
        growth = 0.5 * (growth + neighbour_mean(growth, surface.edges.pairs))
    return numpy.exp(growth[:, 0])


def carried_back(
    vertices: numpy.ndarray,
    facing: numpy.ndarray,
    surface: Surface,
    target_quads: int,
    planes: Sequence[Plane] = (),
) -> numpy.ndarray:
    # From the softened surface to the same place of the one it came from.
    seam = Seam.of(surface.points, surface.triangles, planes)
    soft = surface.moved(softened(surface, seam))
    quad = quad_size(float(surface.areas.sum()), target_quads)
    return carried(vertices, soft, surface.points, facing, _WALL_REACH * quad)


def softened(surface: Surface, seam: Seam | None = None) -> numpy.ndarray:
    count, surface = len(surface.points), _whole(surface, seam)
    soft, border = surface.points, surface.edges.border
    for _ in range(_SOFTENING):
        eased = 0.5 * (soft + neighbour_mean(soft, surface.edges.pairs))
        eased[border] = surface.points[border]
        soft = eased
    return soft[:count]


def _whole(surface: Surface, seam: Seam | None) -> Surface:
    # With its reflections, the surface goes on past the seam. Its own vertices come first.
    if seam is None or not seam.planes:
        return surface
    return Surface.of(*joined(surface.points, surface.triangles, seam))


def _of_part(whole: Curvature, surface: Surface) -> Curvature:
    count = len(surface.points)
    return Curvature(whole.bends[:count], whole.directions[:count])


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
