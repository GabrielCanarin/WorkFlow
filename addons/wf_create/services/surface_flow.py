# Designs the flow the quads follow: creases and corners become edges, rings keep the loops closed
# and the rest runs along the bends of the surface. It is drawn on a softened copy, because every
# dent smaller than the quads that stay would only add irregular vertices, and carried back at the
# end.
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy

from ..core.mirror import Plane
from ..core.quads import quad_size
from .polylines import Line, point_tree, resampled, samples, smoothed, tangents
from .surface_chains import lay_lines
from .surface_drawn import beside_guides, drawn_on_part, on_part, snapped, stretches
from .surface_field import irregular_vertices, quad_directions
from .surface_lines import Curvature, crease_lines, surface_curvature
from .surface_mirror import Seam, joined
from .surface_rims import on_the_ridge
from .surface_rings import closed_rings
from .surface_soften import softened
from .surface_topology import Surface, connected_labels, neighbour_mean, quad_edges

# In the quads that stay: bumps closer to each other than this do not turn the flow.
_WAVE = 3.0
# A loose piece that would lose more than this share of its surface keeps smaller bumps too, the
# smallest first, and all of them in the end.
_LOST, _SMALLER = 0.05, (0.4, 0.15, 0.0)
_CARRIED_BLUR = 3
# How much larger, as a power of e, one quad may be than the one beside it.
_GROWTH, _GROWTH_ROUNDS, _SETTLED = 0.2, 100, 1e-3
# How far the sizes are evened out, in quads.
_EVEN = 1.0
# Two walls of a thin sheet are told apart by the way they face.
_WALL_REACH = 0.8
# In quads: how far from a part of the mesh the guides on it lie at the most, and the shortest piece
# of one that is followed there, which has some points at least.
_ON_SURFACE, _SHORTEST_GUIDE, _FEWEST_POINTS = 0.4, 5.0, 4
# In quads: the shortest line that is held, how closely its points lie and how much the shake of the
# hand is evened out.
_SHORTEST_ROW, _DRAWN_STEP, _DRAWN_BLUR = 4.0, 0.5, 8
# Beside a drawn line the quads that stay are this much smaller, so that the rings around it are
# there, up to so many quads away and less and less until twice as far.
_BESIDE_LINES, _BESIDE_REACH = 0.7, 3.0
# In quads: how closely a row is saved, and how far an edge of the finished quads may be from it.
# As a cosine, how much the edge runs its way.
_ROW_STEP, _ON_ROW, _ALONG_ROW = 0.25, 0.35, 0.85
# In the quads that stay: a line that turns by more than an eighth over this length has a corner
# there, and as a cosine that turn. The last is the shortest piece that is still held beside it.
_CORNER_REACH, _CORNER_TURN, _SHORTEST_PIECE = 2.0, 0.7071, 0.6
# It is let go only with a pair of irregular vertices this near.
_CORNER_ROOM = 1.5


@dataclass(frozen=True)
class Flow:
    # The softened surface with the lines laid on it, the triangles beside each edge the quads must
    # follow (convex or not, triangle, corner) and the direction of the quads on each triangle.
    points: numpy.ndarray
    triangles: numpy.ndarray
    sharp: numpy.ndarray
    directions: numpy.ndarray
    # The side wanted for the quads at each vertex, beside the others. Empty when all are alike.
    # The flow does not know: quads that change size along it would slant.
    sizes: numpy.ndarray
    # The points on the surface before it was softened and after, with no lines laid on it.
    firm: numpy.ndarray
    soft: numpy.ndarray
    # The rows the user asked for, as points close together and the way each one runs there.
    rows: numpy.ndarray
    row_ways: numpy.ndarray
    # How near each vertex is to one of them, from 0 to 1. Empty when there are none.
    near: numpy.ndarray


def design_flow(  # noqa: PLR0913 - the surface and what the user asked for
    points: numpy.ndarray,
    triangles: numpy.ndarray,
    dense_quads: int,
    target_quads: int,
    planes: Sequence[Plane] = (),
    *,
    sizes: numpy.ndarray | None = None,
    drawn: Sequence[Line] = (),
    rims: Sequence[Line] = (),
    guides: Sequence[Line] | None = None,
) -> Flow:
    # The flow is for `dense_quads`, of which `target_quads` stay. `drawn` are lines of the user,
    # anywhere beside the whole mesh. `guides` are lines found on it, and take their place.
    surface, seam = Surface.of(points, triangles), Seam.of(points, triangles, planes)
    area = float(surface.areas.sum())
    quad = quad_size(area, dense_quads)
    beside = numpy.flatnonzero(seam.on.any(axis=1))
    creases = crease_lines(surface, _curvature(surface, seam), quad, beside)
    if guides is None:
        drawn = drawn_on_part(drawn, planes)
    else:
        drawn = on_part(guides, planes, quad) if planes else _near_surface(guides, surface, quad)
    drawn = snapped(drawn, creases, planes, quad)
    creases = beside_guides(creases, drawn, quad)
    rims = beside_guides(on_the_ridge(on_part(rims, planes, quad), surface, quad), drawn, quad)
    creases = beside_guides(creases, rims, quad)
    sizes = numpy.zeros(0) if sizes is None else _gradual(sizes, surface, quad)
    soft = _softened(surface, _WAVE * quad_size(area, target_quads), seam)
    creases, drawn = _on_soft(creases, surface, soft), _on_soft(drawn, surface, soft)
    rims = _on_soft(rims, surface, soft)
    whole_rows, stay = drawn_rows(drawn, quad), quad_size(area, target_quads)
    nothing = numpy.zeros((0, 2), dtype=numpy.int64)
    bends = _curvature(soft, seam)
    directions = quad_directions(soft, bends, rims + creases, nothing, quad, drawn=drawn)
    irregular = irregular_vertices(soft, directions)
    spots = soft.points[irregular]
    loose = [loose_corners(group, stay, spots) for group in (creases, drawn, rims)]
    if [len(group) for group in loose] != [len(group) for group in (creases, drawn, rims)]:
        creases, drawn, rims = loose
        directions = quad_directions(soft, bends, rims + creases, nothing, quad, drawn=drawn)
        irregular = irregular_vertices(soft, directions)
    # Lines become edges where there is room, and first the ones the user asked for.
    rows = drawn_rows(drawn, quad)
    held = rows + rims + beside_guides(creases, rows, quad)
    held += closed_rings(soft, directions, irregular, held, quad)
    laid, hard = lay_lines(soft, held)
    laid = laid.moved(seam.hold(laid.points))
    directions = quad_directions(laid, bends, held, hard, quad, drawn=drawn)
    # The quads beside guides get their sizes when some of them are taken out.
    near = numpy.zeros(0) if guides is not None else _near(soft.points, rows, quad)
    return Flow(
        laid.points,
        surface.triangles,
        _sharp_sides(laid, hard),
        directions,
        _smaller_beside(sizes, near),
        surface.points,
        soft.points,
        *samples(whole_rows, _ROW_STEP * quad),
        near,
    )


def _near_surface(guides: Sequence[Line], surface: Surface, quad: float) -> list[Line]:
    # What of the guides of a whole mesh lies on this part of it.
    walls = surface.tree()
    return [
        part
        for line in guides
        for part in stretches(Line(line.points), walls.nearest(line.points)[3] < _ON_SURFACE * quad)
        if len(part.points) >= _FEWEST_POINTS and part.length > _SHORTEST_GUIDE * quad
    ]


def _softened(surface: Surface, wave: float, seam: Seam) -> Surface:
    soft = surface.moved(softened(surface, numpy.full(len(surface.points), wave), seam))
    ends = surface.edges.pairs.T
    labels = connected_labels(len(surface.points), ends[0], ends[1])
    pieces = numpy.unique(labels, return_inverse=True)[1]
    if not pieces.any():
        return soft
    beside = pieces[surface.triangles[:, 0]]
    whole = numpy.bincount(beside, surface.areas)
    for share in _SMALLER:
        thin = numpy.bincount(beside, soft.areas) < (1 - _LOST) * whole
        if not thin.any():
            break
        own = numpy.flatnonzero(thin[pieces])
        points = soft.points.copy()
        points[own] = surface.points[own]
        if share:
            place = numpy.full(len(points), -1)
            place[own] = numpy.arange(len(own))
            some = Surface.of(points[own], place[surface.triangles[thin[beside]]])
            waves = numpy.full(len(own), share * wave)
            points[own] = softened(some, waves, replace(seam, on=seam.on[own]))
        soft = surface.moved(points)
    return soft


def drawn_rows(lines: Sequence[Line], quad: float) -> list[Line]:
    # Where the edges along the lines the user drew go, without the shake of the hand.
    return [
        smoothed(resampled(line, _DRAWN_STEP * quad), _DRAWN_BLUR)
        for line in lines
        if line.length > _SHORTEST_ROW * quad
    ]


def loose_corners(lines: Sequence[Line], stay: float, irregular: numpy.ndarray) -> list[Line]:
    # A line held all the way around a tight corner turns the rows with it, which takes an irregular
    # vertex on either side. Let go there, the rows of its two sides cross as a plain grid.
    # `irregular` are the vertices the lines leave when all of them are held.
    if not len(irregular):
        return list(lines)
    step, held, tree = stay / 8, [], point_tree(irregular)
    reach = round(_CORNER_REACH * stay / step / 2)
    for line in lines:
        if line.length < 2 * _CORNER_REACH * stay:
            held.append(line)
            continue
        even = resampled(line, step)
        along, place = tangents(even), numpy.arange(len(even.points))
        if line.closed:
            before, after = (place - reach) % (len(place) - 1), (place + reach) % (len(place) - 1)
        else:
            before, after = numpy.maximum(place - reach, 0), numpy.minimum(place + reach, place[-1])
        turning = (along[before] * along[after]).sum(axis=1) < _CORNER_TURN
        around = [len(tree.find_range(place, _CORNER_ROOM * stay)) > 1 for place in even.points]
        for turn in stretches_of(turning):
            turning[turn] = numpy.any(numpy.array(around)[turn])
        if not turning.any():
            held.append(line)
            continue
        pieces = stretches(even, ~turning)
        held += [piece for piece in pieces if piece.length > _SHORTEST_PIECE * stay]
    return held


def stretches_of(chosen: numpy.ndarray) -> list[slice]:
    changes = numpy.flatnonzero(numpy.diff(numpy.concatenate(([0], chosen.astype(int), [0]))))
    return [slice(start, end) for start, end in changes.reshape(-1, 2).tolist()]


def _smaller_beside(sizes: numpy.ndarray, near: numpy.ndarray) -> numpy.ndarray:
    if not len(near):
        return sizes
    return (sizes if len(sizes) else 1.0) * _BESIDE_LINES**near


def _near(points: numpy.ndarray, rows: Sequence[Line], quad: float) -> numpy.ndarray:
    places, _ = samples(rows, _ROW_STEP * quad)
    if not len(places):
        return numpy.zeros(0)
    tree = point_tree(places)
    away = tree.nearest(points)[1]
    return numpy.clip(2 - away / (_BESIDE_REACH * quad), 0, 1)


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
    nearest, away = tree.nearest(points[edges].mean(axis=1))
    near = away < _ON_ROW * numpy.median(lengths)
    same = (along * ways[nearest]).sum(axis=1)
    return edges[near & (numpy.abs(same) > _ALONG_ROW * lengths)]


def _whole(surface: Surface, seam: Seam) -> Surface:
    # With its reflections, the surface goes on past the seam. Its own vertices come first.
    if not seam.planes:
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
    found, _, faces, _ = tree.nearest(places, facing, reach)
    corners = source.triangles[faces]
    a, b, c = (source.points[corners[:, corner]] for corner in range(3))
    one, other, inside = b - a, c - a, found - a
    aa, ab, bb = (one * one).sum(axis=1), (one * other).sum(axis=1), (other * other).sum(axis=1)
    pa, pb = (inside * one).sum(axis=1), (inside * other).sum(axis=1)
    area = aa * bb - ab * ab + 1e-30
    second = numpy.clip((bb * pa - ab * pb) / area, 0, 1)
    third = numpy.clip((aa * pb - ab * pa) / area, 0, 1)
    whole = numpy.maximum(second + third, 1)
    shares = numpy.stack((1 - (second + third) / whole, second / whole, third / whole), axis=1)
    return (target[corners] * shares[:, :, None]).sum(axis=1)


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
