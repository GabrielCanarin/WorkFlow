# The least squares of the finish, turn by turn: where each vertex should lie on the shape, on its
# guides and beside its mate, and which places of the shape the quads do not reach. The library
# solves each turn.
import ctypes
import weakref
from dataclasses import dataclass
from typing import Self

import numpy

from ...services.polylines import point_tree
from ...services.surface_grid import Grid
from ...services.surface_topology import halves, quad_vertex_normals, vertex_sum
from ..native import (
    LIBRARY,
    THREADS,
    NearestPlaces,
    address,
    as_doubles,
    as_indices,
    nearest_index,
)
from ..quad_mesh import QuadMesh
from ..shape import Shape
from ..vectors import soft_unit
from .followed import Followed
from .guide_places import GuidePlaces
from .walls import Walls
from .widths import Widths

# In quads.
_REACH = 0.9
_NOT_REACHED, _TOO_FAR = 0.07, 3
# As a cosine: the nearest place of the shape looks another way, so it is of another wall.
_FACING = 0.2
_MATES = 2.6
# Where the shape is not the same on both sides, in quads: how far off the mate's place may be
# before the pull fades, and the ring round an unlike place where it does.
_OFF, _UNLIKE_FROM, _UNLIKE_OVER = 1.2, 1.5, 2
_SAMPLES, _CORNER_SAMPLES = 24000, 30000
# The places that the quads do not reach are looked for again after so many turns.
_LOOK_EVERY = 6
# So many turns at the end hold the vertices on the shape more strictly.
_STRICT_TURNS, _STRICT = 6, 3.0


@dataclass(frozen=True)
class _Places:
    # Places of the shape and which way it looks there.
    points: numpy.ndarray
    normals: numpy.ndarray

    def only(self, chosen: numpy.ndarray) -> Self:
        return type(self)(self.points[chosen], self.normals[chosen])


@dataclass(frozen=True)
class _Unreached:
    # Places the mesh does not reach: the nearest triangle of it, where, its normal and how far, in
    # quads.
    places: _Places
    triangles: numpy.ndarray
    near: _Places
    away: numpy.ndarray


class Solve:
    def __init__(
        self, shape: Shape, mesh: QuadMesh, grid: Grid, mates: numpy.ndarray, quad: float
    ) -> None:
        self._shape, self._grid, self._quad = shape, grid, quad
        self._points = numpy.array(mesh.points, dtype=numpy.float64, order="C")
        self._quads, self._triangles = mesh.quads, as_indices(halves(mesh.quads))
        corners = as_indices(mesh.quads)
        self._solver = ctypes.c_void_p(
            LIBRARY.finish_new(
                len(self._points),
                len(corners),
                address(corners),
                ctypes.c_double(quad),
                ctypes.c_double(shape.mirror or 0),
                THREADS,
            )
        )
        weakref.finalize(self, LIBRARY.finish_free, self._solver)
        first = numpy.flatnonzero((mates >= 0) & (numpy.arange(len(mates)) <= mates))
        pairs = as_indices(numpy.stack((first, mates[first]), axis=1))
        LIBRARY.finish_set_mates(
            self._solver, address(as_indices(mates)), len(pairs), address(pairs)
        )
        self._pull = _MATES * self._alike(pairs) / quad
        self._everywhere = _spread_over(shape)
        self._barred = numpy.zeros(len(self._triangles), dtype=bool)
        self._mates = mates
        self._held = numpy.zeros(0, dtype=numpy.int64)
        self._guides: list[tuple[GuidePlaces, numpy.ndarray]] = []
        self._guide_weight = 0.0

    def _alike(self, pairs: numpy.ndarray) -> numpy.ndarray:
        # Sides that differ in shape keep their own: the pull fades there.
        if not len(pairs):
            return numpy.ones(0)
        shape, quad = self._shape, self._quad
        one, other = (self._points[column] for column in pairs.T)
        there = shape.mirrored(one)
        off = shape.nearest(there)[3] / quad + shape.nearest(shape.mirrored(other))[3] / quad
        alike = 1 / (1 + (off / _OFF) ** 4)
        if shape.unlike is None:
            return alike
        unlike = point_tree(shape.unlike)
        away = numpy.minimum(unlike.nearest(one)[1], unlike.nearest(there)[1]) / quad
        return alike * numpy.clip((away - _UNLIKE_FROM) / _UNLIKE_OVER, 0, 1)

    def follow(self, followed: Followed, weight: float) -> None:
        vertices = [vertex for vertex, guides in followed.on.items() for _ in guides]
        numbers = numpy.array([i for guides in followed.on.values() for i in guides], dtype=int)
        self._held = numpy.array(vertices, dtype=numpy.int64)
        self._guides = [
            (guide, chosen)
            for i, guide in enumerate(followed.guides)
            if len(chosen := numpy.flatnonzero(numbers == i))
        ]
        self._guide_weight = weight
        LIBRARY.finish_set_guides(self._solver, len(self._held), address(as_indices(self._held)))

    def want(self, widths: Widths, straight: float) -> None:
        # `straight`: how much straight rows weigh.
        grid = self._grid
        side = numpy.flatnonzero(grid.straight_on >= 0)
        after = grid.straight_on[side]
        once = grid.start[side] < grid.end[after]
        side, after = side[once], after[once]
        rows = as_indices(numpy.stack((grid.start[side], grid.end[side], grid.end[after]), axis=1))
        LIBRARY.finish_set_rows(self._solver, len(rows), address(rows), ctypes.c_double(straight))
        LIBRARY.finish_set_edges(
            self._solver,
            len(grid.pairs),
            address(as_indices(grid.pairs)),
            address(as_doubles(widths.lengths)),
            address(as_doubles(widths.weights)),
        )

    def reach_no_farther(self) -> None:
        # The quads are a part of a mesh: the shape beyond their border is not for them to reach.
        beside = self._grid.border.copy()
        beside[self._quads[beside[self._quads].any(axis=1)]] = True
        self._barred = beside[self._triangles].any(axis=1)

    def solved(self, turns: int) -> numpy.ndarray:
        walls, places = Walls(self._quads), self._everywhere
        for turn in range(turns):
            look = turn % _LOOK_EVERY == 0
            unreached = self._nearest(self._everywhere if look else places)
            if look:
                unreached = self._only_unreached(unreached)
                places = unreached.places
            before = self._points.copy()
            self._turn(turn, turns, unreached)
            self._points = walls.kept(before, self._points, self._mates)
        return self._points

    def _nearest(self, places: _Places) -> _Unreached:
        near, normals, triangles, away = NearestPlaces(self._points, self._triangles)(places.points)
        return _Unreached(places, triangles, _Places(near, normals), away / self._quad)

    def _only_unreached(self, found: _Unreached) -> _Unreached:
        some = found.away > _NOT_REACHED
        if self._barred.any():
            some &= (found.away < _TOO_FAR) & ~self._barred[found.triangles]
        some = numpy.flatnonzero(some)
        return _Unreached(
            found.places.only(some), found.triangles[some], found.near.only(some), found.away[some]
        )

    def _turn(self, turn: int, turns: int, unreached: _Unreached) -> None:
        feet, sure = self._feet()
        guides = self._guide_places()
        guide_weight = self._guide_weight * min(1, 0.25 + turn / 8)
        pull = as_doubles(self._pull * min(1, 0.3 + turn / 10))
        LIBRARY.finish_turn(
            self._solver,
            address(self._points),
            ctypes.c_double(guide_weight),
            address(guides.points),
            address(guides.normals),
            ctypes.c_double(_STRICT if turn >= turns - _STRICT_TURNS else 1),
            address(as_doubles(feet.points)),
            address(as_doubles(feet.normals)),
            address(sure.astype(numpy.int8)),
            len(unreached.away),
            address(as_doubles(unreached.places.points)),
            address(as_doubles(unreached.places.normals)),
            address(as_indices(unreached.triangles)),
            address(as_doubles(unreached.near.points)),
            address(as_doubles(unreached.near.normals)),
            address(as_doubles(unreached.away)),
            address(pull),
        )

    def _feet(self) -> tuple[_Places, numpy.ndarray]:
        # Where each vertex lies on the shape, and whether that is sure: else it holds its place.
        points = self._points
        normals = quad_vertex_normals(points, self._quads)
        places, ways, away = self._shape.walls.facing(points, normals, _REACH * self._quad)
        facing = (self._shape.nearest(points)[1] * normals).sum(axis=1) > _FACING
        sure = (away >= 0) & facing
        return _Places(
            numpy.where(sure[:, None], places, points), numpy.where(sure[:, None], ways, normals)
        ), sure

    def _guide_places(self) -> _Places:
        # For each vertex on a guide the place of the guide that is nearest, and the way it runs.
        places, ways = numpy.zeros((len(self._held), 3)), numpy.zeros((len(self._held), 3))
        for guide, chosen in self._guides:
            nearest = nearest_index(guide.points, self._points[self._held[chosen]])
            places[chosen], ways[chosen] = guide.points[nearest], guide.ways[nearest]
        return _Places(places, ways)


def _spread_over(shape: Shape) -> _Places:
    # Places all over the shape by its area, then corners of it.
    chance = numpy.random.default_rng(0)
    corners = shape.points[shape.triangles]
    across = numpy.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    areas = numpy.linalg.norm(across, axis=1)
    chosen = chance.choice(len(corners), _SAMPLES, p=areas / areas.sum())
    shares = chance.dirichlet([1, 1, 1], _SAMPLES)
    within = (corners[chosen] * shares[:, :, None]).sum(axis=1)
    count = len(shape.points)
    some = chance.choice(count, min(count, _CORNER_SAMPLES), replace=False)
    normals = vertex_sum(count, shape.triangles.T.ravel(), numpy.tile(across, (3, 1)))
    return _Places(
        numpy.concatenate((within, shape.points[some])),
        numpy.concatenate((soft_unit(across[chosen]), soft_unit(normals[some]))),
    )
