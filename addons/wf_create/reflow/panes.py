# Closed pieces of two walls that nearly touch, like the windows of a car. Whatever asks for the
# nearest place takes one wall for the other, so quads are laid on one wall only and the other one
# gets a copy of them.
import math
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from itertools import pairwise

import numpy

from ..services.surface_fit import folded_vertices
from ..services.surface_gaps import border_loops
from ..services.surface_topology import (
    Edges,
    Surface,
    Walls,
    connected_labels,
    counted_edges,
    cross,
    face_normals,
    quad_vertex_normals,
    unit,
    vertex_sum,
)
from .crossing import crossing_quads
from .pieces import Pieces, piece_under
from .quad_mesh import QuadMesh

# In quads: how far apart the two walls are at most, and the least a piece measures.
_THIN, _SMALLEST = 0.35, 4.0
# A wall stands off the other one so many times as far as it does in most places at most.
_UNEVEN = 2.0
# As a cosine: how squarely the walls face each other, and how far a wall may turn over an edge.
_FACING, _FOLD = -0.6, -0.3
# The least of the surface that has the other wall behind it, and the share a whole wall has.
_WALLED, _SHARES = 0.9, (0.4, 0.6)
# As shares of how far apart the walls are: closer than the first one they meet, and what is laid
# from the copy to the wall at least.
_MEET, _LEAST = 0.4, 0.5
# How often the copy comes nearer, by half of the way, where it folds or goes through the other.
_SHALLOWER = 5
# How often a way through the plate is turned to quads it runs along, and what that is as a cosine.
_LEANINGS, _ASTRIDE = 10, 0.3
# In quads: how far under the wall a look at the other one starts.
_UNDER = 1e-4


@dataclass(frozen=True)
class _Pane:
    piece: int
    # The triangles no quads are laid on, the wall with quads and the one that gets the copy, and
    # how far apart they are in most places.
    left_out: numpy.ndarray
    laid: Walls
    other: Walls
    usual: float
    # Whether its triangles look at each other instead of away.
    inside_out: bool

    def thickness(self, places: numpy.ndarray) -> numpy.ndarray:
        # How far the other wall is where each place is on this one.
        return self.other.nearest(self.laid.nearest(places)[0])[3]


class Panes:
    def __init__(self, pieces: Pieces, *, alike: bool = False) -> None:
        # `alike`: whether left and right are made each other's image. Two walls that already are,
        # one on each side of the middle, stay as they are.
        self._pieces = pieces
        self._panes = list(_found(pieces, alike))

    def __len__(self) -> int:
        return len(self._panes)

    @cached_property
    def _stays(self) -> numpy.ndarray:
        stays = numpy.ones(len(self._pieces.triangles), dtype=bool)
        for pane in self._panes:
            stays[pane.left_out] = False
        return stays

    @property
    def one_wall(self) -> tuple[numpy.ndarray, numpy.ndarray]:
        # The whole mesh with a single wall of each pane.
        used, triangles = numpy.unique(self._pieces.triangles[self._stays], return_inverse=True)
        return self._pieces.points[used], triangles.reshape(-1, 3)

    def count(self, asked: int) -> int:
        # How many quads that mesh gets to have about `asked` with the other walls.
        whole, rims = float(self._pieces.areas.sum()), sum(map(self._around, self._panes))
        side = (rims + math.sqrt(rims**2 + 4 * asked * whole)) / (2 * asked)
        return max(1, round(float(face_normals(*self.one_wall)[1].sum()) / side**2))

    def _around(self, pane: _Pane) -> float:
        own = self._pieces.triangles_of[pane.piece]
        edges, uses = counted_edges(self._pieces.corners[own[self._stays[own]]])
        ends = self._pieces.places[edges[uses == 1]]
        return float(numpy.linalg.norm(ends[:, 0] - ends[:, 1], axis=1).sum())

    def closed(self, mesh: QuadMesh) -> QuadMesh:
        # `mesh`: quads on the single walls. The same with the other walls.
        if not self._panes:
            return mesh
        pieces, stays = self._pieces, self._stays
        under = piece_under(mesh, pieces.points, pieces.triangles[stays], pieces.piece[stays])
        piece = under[mesh.quads[:, 0]]
        points, quads, count = [mesh.points], [mesh.quads], len(mesh.points)
        for pane in self._panes:
            own = mesh.quads[piece == pane.piece]
            if len(own):
                turned = -1 if pane.inside_out else 1
                copied, faces = _other_wall(mesh.points, own[:, ::turned], pane, count)
                points.append(copied)
                quads.append(faces[:, ::turned])
                count += len(copied)
        return QuadMesh(numpy.concatenate(points), numpy.concatenate(quads))


def may_be_panes(pieces: Pieces, count: int) -> bool:
    # Whether all of them are thin enough for it where so many quads are asked for.
    quad = math.sqrt(pieces.areas.sum() / count)
    return bool(pieces.closed.all() and (numpy.abs(_thickness(pieces)) < _THIN * quad).all())


def _found(pieces: Pieces, alike: bool) -> Iterator[_Pane]:
    middle, thickness = _middle(pieces), _thickness(pieces)
    thin = numpy.abs(thickness) < _THIN * pieces.quad
    large = pieces.areas > _SMALLEST * pieces.quad**2
    for piece in numpy.flatnonzero(pieces.closed & thin & large).tolist():
        own, inside_out = pieces.triangles_of[piece], bool(thickness[piece] < 0)
        used, triangles = numpy.unique(pieces.corners[own], return_inverse=True)
        triangles = triangles.reshape(-1, 3)[:, :: -1 if inside_out else 1]
        surface = Surface.of(pieces.places[used] - middle, triangles)
        walls = _two_walls(surface, pieces.quad)
        if walls is None:
            continue
        laid, other, usual = walls
        if alike and _is_between(surface, laid, usual, pieces.middle - middle[0]):
            continue
        sides = (Walls(surface.points + middle, surface.triangles[at]) for at in (laid, other))
        yield _Pane(piece, own[~laid], *sides, usual, inside_out)


def _is_between(surface: Surface, laid: numpy.ndarray, usual: float, middle: float) -> bool:
    # Whether the shape reaches over both sides of the middle and the laid wall over one of them.
    whole = surface.points[:, 0] - middle
    wall = surface.points[surface.triangles[laid], 0] - middle
    return whole.min() < 0 < whole.max() and min(-wall.min(), wall.max()) < usual / 2


def _middle(pieces: Pieces) -> numpy.ndarray:
    return (pieces.places.min(axis=0) + pieces.places.max(axis=0)) / 2


def _thickness(pieces: Pieces) -> numpy.ndarray:
    # By piece, for a closed one of two walls: how far apart they are all in all, less than nothing
    # for one that is inside out.
    middle = _middle(pieces)
    first, second, third = (pieces.places[pieces.corners[:, at]] - middle for at in range(3))
    volumes = numpy.einsum("ni,ni->n", first, cross(second, third)) / 6
    return 2 * numpy.bincount(pieces.piece, volumes) / numpy.maximum(pieces.areas, 1e-30)


def _two_walls(surface: Surface, quad: float) -> tuple[numpy.ndarray, numpy.ndarray, float] | None:
    # The triangles of the wall that looks away from the origin, those of the other one, and how far
    # apart the walls are. What joins them is on neither.
    (backed, usual), edges = _backed(surface, quad), surface.edges
    if surface.areas[backed].sum() < _WALLED * surface.areas.sum():
        return None
    one, other = edges.left, edges.right
    turns = numpy.einsum("ni,ni->n", surface.normals[one], surface.normals[other])
    goes_on = backed[one] & backed[other] & (turns > _FOLD)
    part = connected_labels(len(backed), one[goes_on], other[goes_on])
    share = numpy.bincount(part, surface.areas) / surface.areas.sum()
    whole = numpy.flatnonzero((share > _SHARES[0]) & (share < _SHARES[1]))
    if not len(whole):
        return None
    # The other wall may be in several parts.
    outwards = numpy.einsum("ni,ni->n", surface.middles(), surface.normals) * surface.areas
    outer = part == max(whole, key=numpy.bincount(part, outwards).__getitem__)
    inner = backed & ~outer
    return _spread(edges, outer, inner), _spread(edges, inner, outer), usual


def _backed(surface: Surface, quad: float) -> tuple[numpy.ndarray, float]:
    # Whether the other wall is right behind each triangle, and how far behind most of them.
    starts = surface.middles() - _UNDER * quad * surface.normals
    facing, met, away = surface.tree().cast(starts, -surface.normals, _THIN * quad)
    met = met & (numpy.einsum("ni,ni->n", facing, surface.normals) < _FACING)
    if not met.any():
        return met, 0.0
    order = numpy.flatnonzero(met)[numpy.argsort(away[met], kind="stable")]
    reached = numpy.cumsum(surface.areas[order])
    usual = float(away[order[numpy.searchsorted(reached, reached[-1] / 2)]])
    return met & (away <= _UNEVEN * usual), usual


def _spread(edges: Edges, wall: numpy.ndarray, other: numpy.ndarray) -> numpy.ndarray:
    # The wall with what hangs on it and does not touch the other one.
    one, two = edges.left, edges.right
    rest = ~(wall | other)
    beside = rest[one] & rest[two]
    part = connected_labels(len(rest), one[beside], two[beside])
    touches = numpy.zeros((2, len(rest)), dtype=bool)
    for own, side in zip(touches, (wall, other), strict=True):
        own[part[one[side[two]]]] = True
        own[part[two[side[one]]]] = True
    return wall | (rest & touches[0][part] & ~touches[1][part])


def _other_wall(
    points: numpy.ndarray, quads: numpy.ndarray, pane: _Pane, first: int
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Copies of the points of the quads, numbered from `first` on, and the quads that close them.
    used, own = numpy.unique(quads, return_inverse=True)
    own, places = own.reshape(-1, 4), points[used]
    apart, loops = pane.thickness(places), border_loops(own)
    if not loops:
        # Quads that go all the way round have both walls.
        return points[:0], quads[:0]
    joined = _where_walls_meet(own, loops, apart < _MEET * pane.usual)
    one, two = numpy.array([side for loop in loops for side in pairwise((*loop, loop[0]))]).T
    open_side = ~(joined[one] & joined[two])
    one, two = one[open_side], two[open_side]
    count = len(places)
    behind = numpy.where(joined, numpy.arange(count), count + numpy.arange(count))
    between = numpy.stack((one, two, behind[two], behind[one]), axis=1)
    # Turned over round the same diagonal, a quad that is not flat does not cross its copy.
    closed = numpy.concatenate((own, behind[own[:, [0, 3, 2, 1]]], between))
    depth = numpy.clip(apart, _LEAST * pane.usual, _UNEVEN * pane.usual)
    copies = _behind(places, closed, len(own), depth)
    names = numpy.concatenate((used, first - 1 + numpy.cumsum(~joined)))
    return copies[~joined], names[closed[len(own) :]]


def _behind(
    places: numpy.ndarray, closed: numpy.ndarray, laid: int, depth: numpy.ndarray
) -> numpy.ndarray:
    # The points so far behind the first `laid` quads. Less where quads are small in a bend or
    # near an edge, so that nothing folds or goes through the wall in front.
    inwards, depth, count = _inwards(places, closed[:laid]), depth.copy(), len(places)
    copies = places + depth[:, None] * inwards
    for _ in range(_SHALLOWER):
        whole = QuadMesh(numpy.concatenate((places, copies)), closed)
        wrong = folded_vertices(whole.points, closed)
        through = numpy.array([pair for pair in crossing_quads(whole) if max(pair) >= laid], int)
        wrong[closed[through.ravel()]] = True
        if not wrong.any():
            break
        depth[wrong[:count] | wrong[count:]] /= 2
        copies = places + depth[:, None] * inwards
    return copies


def _inwards(places: numpy.ndarray, quads: numpy.ndarray) -> numpy.ndarray:
    # Away from the wall at each point, and on the same side of every quad around it where one way
    # does that: the mean of quads round a sharp bend may lie in front of one of them.
    ahead, before = (places[numpy.roll(quads, by, axis=1)] - places[quads] for by in (-1, 1))
    normals = unit(cross(ahead.reshape(-1, 3), before.reshape(-1, 3)))
    ways, at = quad_vertex_normals(places, quads), quads.ravel()
    for _ in range(_LEANINGS):
        against = numpy.einsum("ni,ni->n", ways[at], normals) < _ASTRIDE
        if not against.any():
            break
        ways = unit(ways + vertex_sum(len(places), at, normals * against[:, None]) / 3)
    return -ways


def _where_walls_meet(
    quads: numpy.ndarray, loops: list[list[int]], close: numpy.ndarray
) -> numpy.ndarray:
    # The vertices of the borders along which both walls run together: they need no copy. None at
    # all where a quad would end up on the same corners as its copy.
    meets = [numpy.median(close[loop]) > 0 for loop in loops]
    joined = numpy.zeros(len(close), dtype=bool)
    for loop, together in zip(loops, meets, strict=True):
        joined[loop] |= together
    split = any(
        joined[loop].any() and not together for loop, together in zip(loops, meets, strict=True)
    )
    return joined & (not split and not joined[quads].all(axis=1).any())
