# The last few walls that cross and quads that are folded, each place on its own: a wall is drawn as
# a skin over its own rim, wider and wider, a little up or down, and laid on the shape again.
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property

import numpy

from ...services.surface_topology import connected_labels, cross, quad_vertex_normals
from ..native import folded_points
from ..quad_mesh import QuadMesh, edge_uses
from .walls import ShapeWalls, Walls

# With more of them than this the mesh has another trouble.
_MOST = 60
# In quads.
_ONE_PLACE = 3
_AROUND = 9
_REACH = 0.6
_FARTHEST = 1.2
_LIFTS = (0.0, 0.1, -0.1, 0.25, -0.25, 0.5, -0.5)
_CORNER_STEPS = (0.2, 0.4, 0.6, 0.9)
_CORNER_WAYS = 12
_WIDEST = 6
_AROUND_A_CORNER = 3


def untangled(mesh: QuadMesh, shape: ShapeWalls, quad: float) -> QuadMesh:
    # Nothing outside the places moves, and nothing folds that was not folded.
    points, quads = mesh.points.copy(), mesh.quads
    walls = Walls(quads)
    wrong = _wrong(points, quads, walls)
    if not 0 < len(wrong) <= _MOST:
        return mesh
    while len(wrong):
        before = points.copy()
        for middle, here in _places(points, quads, wrong, quad):
            part = _part_round(points, quads, middle, _AROUND * quad)
            skin = _best_skin(part, _own_walls(here, quads), shape, quad)
            if skin is not None:
                points[part.used] = skin
        left = _wrong(points, quads, walls)
        # A skin may cross a wall outside its place: without fewer in all there would be no end.
        if len(left) >= len(wrong):
            points = before
            break
        wrong = left
    for one, other in wrong.tolist():
        if one == other and _folded_quads(points, quads[one : one + 1])[0]:
            _open_quad(points, quads, one, shape, quad)
    return QuadMesh(points, quads)


@dataclass(frozen=True)
class _Part:
    # Some quads of a mesh with names of their own. `used`: the vertices of the mesh they stand for.
    used: numpy.ndarray
    chosen: numpy.ndarray
    mesh: QuadMesh
    whole: numpy.ndarray

    @cached_property
    def walls(self) -> Walls:
        return Walls(self.mesh.quads)

    @cached_property
    def normals(self) -> numpy.ndarray:
        return quad_vertex_normals(self.mesh.points, self.mesh.quads)

    @cached_property
    def folded(self) -> numpy.ndarray:
        return folded_points(self.mesh)

    @cached_property
    def rim(self) -> numpy.ndarray:
        # Where quads that are not of the part, or none, lie beside.
        edges, uses = edge_uses(self.mesh.quads)
        rim = numpy.zeros(len(self.used), dtype=bool)
        rim[edges[uses == 1]] = True
        outside = numpy.zeros(int(self.whole.max()) + 1, dtype=bool)
        outside[self.whole[~self.chosen]] = True
        return rim | outside[self.used]

    @cached_property
    def pieces(self) -> numpy.ndarray:
        # The number of the loose piece that each vertex belongs to.
        return connected_labels(len(self.used), *edge_uses(self.mesh.quads)[0].T)

    @cached_property
    def beside(self) -> numpy.ndarray:
        count = len(self.used)
        first, second = edge_uses(self.mesh.quads)[0].T
        beside = numpy.zeros((count, count))
        beside[first, second] = beside[second, first] = 1
        return beside

    def wrong(self, points: numpy.ndarray) -> int:
        return len(_wrong(points, self.mesh.quads, self.walls))

    def on_shape(
        self, points: numpy.ndarray, shape: ShapeWalls, reach: float
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        normals = quad_vertex_normals(points, self.mesh.quads)
        places, _, distances = shape.facing(points, normals, reach)
        return places, distances >= 0


def _part_of(points: numpy.ndarray, quads: numpy.ndarray, chosen: numpy.ndarray) -> _Part:
    used = numpy.unique(quads[chosen])
    own = QuadMesh(points[used], numpy.searchsorted(used, quads[chosen]))
    return _Part(used, chosen, own, quads)


def _part_round(
    points: numpy.ndarray, quads: numpy.ndarray, middle: numpy.ndarray, reach: float
) -> _Part:
    away = numpy.linalg.norm(points[quads].mean(axis=1) - middle, axis=1)
    return _part_of(points, quads, away < reach)


def _folded_quads(points: numpy.ndarray, quads: numpy.ndarray) -> numpy.ndarray:
    corners = points[quads]
    across = cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])
    folded = numpy.zeros(len(quads), dtype=bool)
    for corner in range(4):
        here = corners[:, corner]
        ahead, behind = corners[:, (corner + 1) % 4] - here, corners[:, (corner + 3) % 4] - here
        folded |= (cross(ahead, behind) * across).sum(axis=1) <= 0
    return folded


def _wrong(points: numpy.ndarray, quads: numpy.ndarray, walls: Walls) -> numpy.ndarray:
    # The pairs of quads that cross, and each folded quad as a pair with itself.
    folded = numpy.flatnonzero(_folded_quads(points, quads))
    return numpy.concatenate((walls.crossings(points), numpy.stack((folded, folded), axis=1)))


def _places(
    points: numpy.ndarray, quads: numpy.ndarray, wrong: numpy.ndarray, quad: float
) -> Iterator[tuple[numpy.ndarray, numpy.ndarray]]:
    # The pairs near the first one that was not looked at, one place after another.
    while len(wrong):
        middle = points[quads[wrong[0, 0]]].mean(axis=0)
        away = numpy.linalg.norm(points[quads[wrong[:, 0]]].mean(axis=1) - middle, axis=1)
        here = away < _ONE_PLACE * quad
        here[0] = True
        yield middle, wrong[here]
        wrong = wrong[~here]


def _grown(chosen: numpy.ndarray, quads: numpy.ndarray, rounds: int) -> numpy.ndarray:
    # The chosen quads and those that share a vertex with one of them.
    for _ in range(rounds):
        touched = numpy.zeros(int(quads.max()) + 1, dtype=bool)
        touched[quads[chosen]] = True
        chosen = touched[quads].any(axis=1)
    return chosen


def _own_walls(pairs: numpy.ndarray, quads: numpy.ndarray) -> list[numpy.ndarray]:
    # The quads of each wall that takes part: a wall is what hangs together over shared vertices.
    # When there are several, all of them at once is one more.
    named = numpy.unique(pairs)
    shared = (quads[named][:, None, :, None] == quads[named][None, :, None, :]).any(axis=(2, 3))
    labels = connected_labels(len(named), *numpy.nonzero(shared))
    walls = [named[labels == label] for label in numpy.unique(labels)]
    return walls if len(walls) == 1 else [*walls, named]


def _best_skin(
    part: _Part, own_walls: list[numpy.ndarray], shape: ShapeWalls, quad: float
) -> numpy.ndarray | None:
    # Of all skins the one with the fewest crossings, then the one that moves least.
    least, best = (part.wrong(part.mesh.points), 0.0), None
    for ring in range(_WIDEST):
        for wall in own_walls:
            free = _free_inside(part, wall, ring)
            if not len(free):
                continue
            for skin in _skins(part, free, shape, quad):
                cost = _cost(part, skin, free, shape, quad)
                if cost is not None and cost < least:
                    least, best = cost, skin
        if best is not None and least[0] == 0:
            break
    return best


def _free_inside(part: _Part, wall: numpy.ndarray, ring: int) -> numpy.ndarray:
    # The vertices of the wall and some rings round it. The outermost row and the rim hold.
    chosen = numpy.zeros(len(part.whole), dtype=bool)
    chosen[wall] = True
    vertices = numpy.unique(part.whole[_grown(chosen, part.whole, ring)])
    inside = numpy.isin(part.used, vertices)
    edge = part.beside[~inside].any(axis=0)
    free = inside & ~edge & ~part.rim
    # A loose piece that is free all over has nothing to be drawn from.
    return numpy.flatnonzero(free & numpy.isin(part.pieces, part.pieces[~free]))


def _skins(
    part: _Part, free: numpy.ndarray, shape: ShapeWalls, quad: float
) -> Iterator[numpy.ndarray]:
    points, beside = part.mesh.points, part.beside
    held = numpy.setdiff1d(numpy.arange(len(points)), free)
    system = numpy.diag(beside.sum(axis=1)[free]) - beside[numpy.ix_(free, free)]
    flat = numpy.linalg.solve(system, beside[numpy.ix_(free, held)] @ points[held])
    lift = numpy.linalg.solve(system, numpy.ones(len(free)))
    lift /= lift.max()
    normal = part.normals[free].mean(axis=0)
    normal /= numpy.linalg.norm(normal) + 1e-30
    for height in _LIFTS:
        skin = points.copy()
        skin[free] = flat + height * quad * lift[:, None] * normal
        places, there = part.on_shape(skin, shape, _REACH * quad)
        laid, going = skin.copy(), free[there[free]]
        laid[going] = places[going]
        yield from (laid, 0.5 * (skin + laid), skin)


def _cost(
    part: _Part, skin: numpy.ndarray, free: numpy.ndarray, shape: ShapeWalls, quad: float
) -> tuple[int, float] | None:
    farthest = numpy.linalg.norm(skin - part.mesh.points, axis=1).max()
    if farthest > _FARTHEST * quad:
        return None
    if (folded_points(QuadMesh(skin, part.mesh.quads)) & ~part.folded).any():
        return None
    places, there = part.on_shape(skin, shape, _REACH * quad)
    off = numpy.where(there, numpy.linalg.norm(skin - places, axis=1) / quad, 1.0)
    return part.wrong(skin), float(farthest / quad + 2 * off[free].mean())


def _open_quad(
    points: numpy.ndarray, quads: numpy.ndarray, folded: int, shape: ShapeWalls, quad: float
) -> None:
    # Often one at an open border, that no skin can move: each corner alone looks round for the
    # nearest place that opens it.
    chosen = numpy.zeros(len(quads), dtype=bool)
    chosen[folded] = True
    part = _part_of(points, quads, _grown(chosen, quads, _AROUND_A_CORNER))
    least, best = (part.wrong(part.mesh.points), 0.0), None
    for corner in numpy.searchsorted(part.used, quads[folded]).tolist():
        for step, place in _places_round(part, corner, shape, quad):
            moved = part.mesh.points.copy()
            moved[corner] = place
            cost = part.wrong(moved), step
            if cost < least:
                least, best = cost, moved
    if best is not None:
        points[part.used] = best


def _places_round(
    part: _Part, corner: int, shape: ShapeWalls, quad: float
) -> Iterator[tuple[float, numpy.ndarray]]:
    normal = part.normals[corner]
    along = numpy.cross(normal, numpy.eye(3)[numpy.abs(normal).argmin()])
    along /= numpy.linalg.norm(along)
    aside = numpy.cross(normal, along)
    for step in _CORNER_STEPS:
        for turn in numpy.arange(_CORNER_WAYS) * (2 * numpy.pi / _CORNER_WAYS):
            way = numpy.cos(turn) * along + numpy.sin(turn) * aside
            place = part.mesh.points[corner] + step * quad * way
            # Without a place on the shape it comes back as it was given.
            yield step, shape.facing(place[None], normal[None], _REACH * quad)[0][0]
