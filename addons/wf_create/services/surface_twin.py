# Two sides that are nearly the reflection of each other: lays one on the other, and tells the
# places that have no counterpart there, like the end of a belt, from those that only moved.
from collections.abc import Sequence
from dataclasses import dataclass

import numpy
from mathutils.bvhtree import BVHTree

from ..core.mirror import Plane
from .polylines import point_tree, reflected
from .surface_flow import nearest_facing
from .surface_gaps import border_loops
from .surface_topology import (
    Surface,
    connected_labels,
    neighbour_mean,
    unit,
    vertex_sum,
)

# In quads: how far to look for the other side and how widely the moves are evened out, from the
# posture of the whole side to the place of each vertex.
_ROUNDS = ((8.0, 8.0), (4.0, 4.0), (2.5, 2.7), (1.5, 1.9), (1.2, 1.2))
# As a cosine: a wall that turns away more than this is another one.
_SAME_WAY = 0.6
# In quads: how far a place may stay from the other side, or be moved apart from what is so near
# around it, before it has no counterpart there. A side that is only bent or moved as a whole takes
# its surroundings along.
_OFF, _ON_ITS_OWN, _AROUND = 0.7, 0.45, 2.7
# The share of such a part that has to face another way than the other side, by this cosine: the
# flanks of a strap do, and a shoulder that is a little higher does not.
_FLANKS, _TURNED = 0.15, 0.75
# In quads: such a part goes on this far over what is still a little apart, up to its very end.
_BARELY, _TO_THE_END = 0.2, 5.0
# In quads: how close a place has to be for its move to count.
_CLOSE = 0.5
# In quads: the area of the smallest part worth quads of its own, the room left around it and how
# far a notch in its outline is evened out.
_SMALLEST, _ROOM, _NOTCH = 12.0, 1.5, 1.5
# In quads: half the width of what is left out, like the edge of a cloth that only waves.
_NARROW = 2.2
# In quads: the way around the largest hole of the mesh that does not count as an open border.
_TINY = 4.0
# In quads: the area of the largest piece that goes along when all around it does.
_LOOSE = 100.0
# In quads: how near the reflection of a place without a counterpart the other side is left out.
_OPPOSITE = 1.2


@dataclass(frozen=True)
class Mesh:
    # Vertices with the edges between them and the way they face.
    points: numpy.ndarray
    pairs: numpy.ndarray
    facing: numpy.ndarray


def vertex_facing(surface: Surface) -> numpy.ndarray:
    weighted = numpy.repeat(surface.normals * surface.areas[:, None], 3, axis=0)
    return unit(vertex_sum(len(surface.points), surface.triangles.ravel(), weighted))


def brought_over(
    mesh: Mesh,
    tree: BVHTree,
    quad: float,
    *,
    rounds: Sequence[tuple[float, float]] = _ROUNDS,
    fixed: numpy.ndarray | None = None,
) -> numpy.ndarray:
    # The vertices moved onto the surface of the tree, each one along with those around it.
    points = mesh.points
    free = numpy.ones(len(points), dtype=bool) if fixed is None else ~fixed
    for reach, width in rounds:
        shift = numpy.zeros_like(points)
        places, facing = _nearest(tree, points[free], mesh.facing[free], reach * quad)
        shift[free] = places - points[free]
        sure = numpy.ones(len(points))
        close = numpy.linalg.norm(shift[free], axis=1) < reach * quad
        sure[free] = close & ((facing * mesh.facing[free]).sum(axis=1) > _SAME_WAY)
        moved = points + spread_out(shift, sure, mesh, width * quad)
        points = numpy.where(free[:, None], moved, points)
    return points


def spread_out(
    values: numpy.ndarray, sure: numpy.ndarray, mesh: Mesh, width: float
) -> numpy.ndarray:
    # The mean around each vertex of what is known, from 0 to 1, to be right.
    ends = mesh.points[mesh.pairs]
    edge = float(numpy.median(numpy.linalg.norm(ends[:, 0] - ends[:, 1], axis=1)))
    whole = numpy.column_stack((values * sure[:, None], sure))
    for _ in range(max(1, round(2 * (width / edge) ** 2))):
        whole = 0.5 * (whole + neighbour_mean(whole, mesh.pairs))
    return whole[:, :-1] / numpy.maximum(whole[:, -1:], 1e-6)


def without_counterpart(surface: Surface, plane: Plane, quad: float) -> numpy.ndarray:
    # The vertices of a surface where its two sides differ, on both of them.
    tree, points, pairs = surface.tree(), surface.points, surface.edges.pairs
    facing = vertex_facing(surface)
    facing[:, plane.axis] *= -1
    other = Mesh(reflected(points, plane), pairs, facing)
    places = brought_over(other, tree, quad)
    nearest, their_facing = _nearest(tree, places, facing, quad)
    gap = numpy.linalg.norm(nearest - places, axis=1) / quad
    move = places - other.points
    around = spread_out(move, (gap < _CLOSE).astype(float), other, _AROUND * quad)
    alone = numpy.linalg.norm(move - around, axis=1) / quad
    turned = (their_facing * facing).sum(axis=1) < _TURNED
    apart = _with_flanks(surface, (gap > _OFF) | (alone > _ON_ITS_OWN), turned)
    apart = _large_enough(surface, apart, _SMALLEST / 6 * quad**2)
    barely = turned | (numpy.maximum(gap, alone) > _BARELY)
    apart = _within(surface, apart, _TO_THE_END * quad, over=barely)
    return _outlined(surface, apart, places, quad)


def _with_flanks(surface: Surface, apart: numpy.ndarray, turned: numpy.ndarray) -> numpy.ndarray:
    part, areas = _parts(surface, apart)
    flanks = numpy.bincount(part, areas * turned, len(apart))
    whole = numpy.bincount(part, areas, len(apart))
    return apart & (flanks > _FLANKS * whole)[part]


def _outlined(
    surface: Surface, apart: numpy.ndarray, places: numpy.ndarray, quad: float
) -> numpy.ndarray:
    # With some room around, what lies opposite, and without notches, holes and specks.
    points = surface.points
    if not apart.any():
        return apart
    part = _calm(surface, _within(surface, apart, _ROOM * quad), quad)
    if not part.any():
        return part
    opposite = point_tree(places[part])
    near = [opposite.find(place)[2] < _OPPOSITE * quad for place in points.tolist()]
    part = _calm(surface, part | numpy.array(near), quad)
    part = _inside_only(surface, _large_enough(surface, part, _SMALLEST * quad**2), quad)
    return _with_loose_pieces(surface, part, quad)


def _calm(surface: Surface, part: numpy.ndarray, quad: float) -> numpy.ndarray:
    # Without notches or narrow ends in its outline.
    part = _within(surface, part, _NOTCH * quad)
    part = ~_within(surface, ~part, (_NOTCH + _NARROW) * quad)
    return _within(surface, part, _NARROW * quad)


def _inside_only(surface: Surface, chosen: numpy.ndarray, quad: float) -> numpy.ndarray:
    # A part that reaches an open border has no rim all around for its quads to start from.
    part, _ = _parts(surface, chosen)
    ends = numpy.zeros(len(chosen), dtype=bool)
    for loop in border_loops(surface.triangles):
        rim = surface.points[loop]
        if numpy.linalg.norm(rim - numpy.roll(rim, 1, axis=0), axis=1).sum() > _TINY * quad:
            ends[part[loop]] = True
    return chosen & ~ends[part]


def _with_loose_pieces(surface: Surface, chosen: numpy.ndarray, quad: float) -> numpy.ndarray:
    # What only hung on the rest through a part goes with it, like the tip of a guard.
    whole, _ = _parts(surface, numpy.ones(len(chosen), dtype=bool))
    touched = numpy.zeros(len(chosen), dtype=bool)
    touched[whole[chosen]] = True
    rest = ~chosen & touched[whole]
    return chosen | (rest & ~_large_enough(surface, rest, _LOOSE * quad**2))


def carried_over(
    apart: numpy.ndarray, copy: numpy.ndarray, surface: Surface, quad: float
) -> numpy.ndarray:
    # From the points of a lighter copy of the surface to its vertices, without the specks it leaves
    # where two walls touch.
    near = point_tree(copy)
    chosen = apart[[near.find(place)[1] for place in surface.points.tolist()]]
    chosen = _large_enough(surface, chosen, _SMALLEST * quad**2)
    return ~_large_enough(surface, ~chosen, _SMALLEST * quad**2)


def _large_enough(surface: Surface, chosen: numpy.ndarray, area: float) -> numpy.ndarray:
    part, areas = _parts(surface, chosen)
    return chosen & (numpy.bincount(part, areas, len(chosen)) > area)[part]


def _parts(surface: Surface, chosen: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Which connected part each of the chosen vertices belongs to, and its area.
    pairs, count = surface.edges.pairs, len(chosen)
    inside = pairs[chosen[pairs].all(axis=1)]
    shares = numpy.repeat(surface.areas / 3, 3)
    areas = numpy.bincount(surface.triangles.ravel(), shares, count) * chosen
    return connected_labels(count, inside[:, 0], inside[:, 1]), areas


def _within(
    surface: Surface, chosen: numpy.ndarray, reach: float, over: numpy.ndarray | None = None
) -> numpy.ndarray:
    # As far as `reach` from the chosen ones, along the edges, and only `over` some of the vertices.
    pairs = surface.edges.pairs
    if over is not None:
        pairs = pairs[(chosen | over)[pairs].all(axis=1)]
    first, second = pairs.T
    lengths = numpy.linalg.norm(surface.points[first] - surface.points[second], axis=1)
    away = numpy.where(chosen, 0.0, numpy.inf)
    while True:
        before = away.copy()
        numpy.minimum.at(away, first, before[second] + lengths)
        numpy.minimum.at(away, second, before[first] + lengths)
        away[away > reach] = numpy.inf
        if numpy.array_equal(away, before):
            return numpy.isfinite(away)


def _nearest(
    tree: BVHTree, points: numpy.ndarray, facing: numpy.ndarray, reach: float
) -> tuple[numpy.ndarray, numpy.ndarray]:
    hits = [
        nearest_facing(tree, place, ahead, reach)[:2]
        for place, ahead in zip(points.tolist(), facing.tolist(), strict=True)
    ]
    found = numpy.array(hits).reshape(-1, 2, 3)
    return found[:, 0], found[:, 1]
