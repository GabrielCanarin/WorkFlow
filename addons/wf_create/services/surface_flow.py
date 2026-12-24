# Designs the flow the quads follow: creases and corners become edges, rings keep the loops closed
# and the rest runs along the bends of the surface. It is drawn on a softened copy, because every
# dent smaller than the quads that stay would only add irregular vertices, and carried back at the
# end.
from collections.abc import Sequence
from dataclasses import dataclass

import numpy
from mathutils.bvhtree import BVHTree

from ..core.mirror import Plane
from ..core.quads import quad_size
from .polylines import Line, point_tree, samples, smoothed
from .surface_chains import lay_lines
from .surface_drawn import beside_guides, drawn_on_part, guides
from .surface_field import irregular_vertices, quad_directions
from .surface_lines import Curvature, crease_lines, surface_curvature
from .surface_mirror import Seam, joined
from .surface_rings import closed_rings
from .surface_soften import softened
from .surface_streams import held_rows
from .surface_topology import Surface, neighbour_mean, quad_edges

# In the quads that stay: bumps closer to each other than this do not turn the flow. Where small
# quads are wanted closer ones do, by this power of their size.
_WAVE, _WAVE_BY_SIZE = 3.0, 0.5
_CARRIED_BLUR = 3
# How much larger, as a power of e, one quad may be than the one beside it.
_GROWTH, _GROWTH_ROUNDS, _SETTLED = 0.2, 100, 1e-3
# How far the sizes are evened out, in quads.
_EVEN = 1.0
# Two walls of a thin sheet are told apart by the way they face.
_SAME_SIDE, _WALL_REACH = 0.2, 0.8
# In quads: how closely a row is saved, and how far an edge of the finished quads may be from it.
# As a cosine, how much the edge runs its way.
_ROW_STEP, _ON_ROW, _ALONG_ROW = 0.25, 0.35, 0.85


@dataclass(frozen=True)
class Flow:
    # The softened surface with the lines laid on it, the triangles beside each edge the quads must
    # follow (convex or not, triangle, corner) and the direction of the quads on each triangle.
    points: numpy.ndarray
    triangles: numpy.ndarray
    sharp: numpy.ndarray
    directions: numpy.ndarray
    # The side wanted for the quads at each vertex, where the mean one is 1. Empty when all are
    # alike. The flow does not know: quads that change size along it would slant.
    sizes: numpy.ndarray
    # The points on the surface before it was softened and after, with no lines laid on it.
    firm: numpy.ndarray
    soft: numpy.ndarray
    # The rows the user asked for, as points close together and the way each one runs there.
    rows: numpy.ndarray
    row_ways: numpy.ndarray


def design_flow(  # noqa: PLR0913 - the surface and what the user asked for
    points: numpy.ndarray,
    triangles: numpy.ndarray,
    dense_quads: int,
    target_quads: int,
    planes: Sequence[Plane] = (),
    *,
    sizes: numpy.ndarray | None = None,
    drawn: Sequence[Line] = (),
) -> Flow:
    # The flow is for `dense_quads`, of which `target_quads` stay. `drawn` are lines of the user,
    # anywhere beside the whole mesh.
    surface, seam = Surface.of(points, triangles), Seam.of(points, triangles, planes)
    area = float(surface.areas.sum())
    quad = quad_size(area, dense_quads)
    beside = numpy.flatnonzero(seam.on.any(axis=1))
    creases = crease_lines(surface, _curvature(surface, seam), quad, beside)
    drawn = guides(drawn_on_part(drawn, planes), creases, planes, quad)
    creases = beside_guides(creases, drawn, quad)
    sizes = numpy.zeros(0) if sizes is None else _gradual(sizes, surface, quad)
    waves = numpy.full(len(surface.points), _WAVE * quad_size(area, target_quads))
    if len(sizes):
        waves *= sizes**_WAVE_BY_SIZE
    soft = surface.moved(softened(surface, waves, seam))
    creases, drawn = _on_soft(creases, surface, soft), _on_soft(drawn, surface, soft)
    nothing = numpy.zeros((0, 2), dtype=numpy.int64)
    bends = _curvature(soft, seam)
    directions = quad_directions(soft, bends, creases + drawn, nothing, quad)
    irregular = irregular_vertices(soft, directions)
    # A crease becomes an edge. A drawn line only says which way the quads beside it run.
    # Both, where there is room, and first the one the user asked for.
    rows = held_rows(soft, directions, drawn, quad)
    held = rows + beside_guides(creases, rows, quad)
    held += closed_rings(soft, directions, irregular, held, quad)
    laid, hard = lay_lines(soft, held)
    laid = laid.moved(seam.hold(laid.points))
    directions = quad_directions(laid, bends, drawn + held, hard, quad)
    return Flow(
        laid.points,
        surface.triangles,
        _sharp_sides(laid, hard),
        directions,
        sizes,
        surface.points,
        soft.points,
        *samples(rows, _ROW_STEP * quad),
    )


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
    soft: numpy.ndarray,
    dense_quads: int,
) -> numpy.ndarray:
    # From the softened surface to the same place of the one it came from.
    quad = quad_size(float(surface.areas.sum()), dense_quads)
    return carried(vertices, surface.moved(soft), surface.points, facing, _WALL_REACH * quad)


def sizes_at(
    places: numpy.ndarray,
    facing: numpy.ndarray,
    surface: Surface,
    sizes: numpy.ndarray,
    dense_quads: int,
) -> numpy.ndarray | None:
    # None when they are all alike.
    if not len(sizes):
        return None
    quad = quad_size(float(surface.areas.sum()), dense_quads)
    return carried(places, surface, sizes[:, None], facing, _WALL_REACH * quad)[:, 0]


def row_edges(
    points: numpy.ndarray,
    quads: numpy.ndarray,
    rows: numpy.ndarray,
    ways: numpy.ndarray,
) -> numpy.ndarray:
    # The edges of the engine's quads that lie along the rows the user asked for.
    edges = quad_edges(quads)
    if not len(rows):
        return edges[:0]
    along = points[edges[:, 1]] - points[edges[:, 0]]
    lengths = numpy.linalg.norm(along, axis=1)
    tree = point_tree(rows)
    found = [tree.find(place) for place in points[edges].mean(axis=1).tolist()]
    near = numpy.array([distance for *_, distance in found]) < _ON_ROW * numpy.median(lengths)
    same = (along * ways[[index for _, index, _ in found]]).sum(axis=1)
    return edges[near & (numpy.abs(same) > _ALONG_ROW * lengths)]


def _whole(surface: Surface, seam: Seam | None) -> Surface:
    # With its reflections, the surface goes on past the seam. Its own vertices come first.
    if seam is None or not seam.planes:
        return surface
    return Surface.of(*joined(surface.points, surface.triangles, seam))


def _curvature(surface: Surface, seam: Seam) -> Curvature:
    count, whole = len(surface.points), surface_curvature(_whole(surface, seam))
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
