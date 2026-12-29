# Thin tubes taken off a shape before any quad is laid: a wire, a rod or a peg of a few quads round
# is laid as a ringed piece of its own, and the body goes on without it, closed where it was.
from dataclasses import dataclass

import bpy
import numpy

from ...core.quads import dense_quads, plain_triangles
from ...services.solid import Mesh
from ...services.surface_prep import reduced
from ...services.surface_relief import without_relief
from ...services.surface_topology import (
    Surface,
    connected_labels,
    counted_edges,
    cross,
    halves,
    neighbour_mean,
    quad_across,
    quad_edges,
    quad_vertex_normals,
    triangle_tree,
    vertex_sum,
)
from ..measure import quad_side
from ..vectors import dots, unit
from .cells import Cells
from .search import tube_lines
from .skin import Solid, skin_without
from .wires import Tube, balls_in, tube_of, without_details

# In quads, how far from a tube the skin still changes.
_REACH = 1.5
# The balls that are taken off: as large as those that fill the tube, times and plus (in quads).
_WIDER, _ROOM = 1.25, 0.25
# In radii of the tube, how far from its middle a wall belongs to something else.
_OTHER_WALL = 1.22
# As a share of the triangles: less that stays is no body, but a chain or a net made of tubes.
_LEAST_BODY = 0.5
# In sides of the quads that the engine lays.
_CELL = 0.25
# In cells, how far from the skin the wall it lies back on may be.
_NEAR_WALL = 1.6
# A part of the skin with fewer quads, or this share of them, is dust.
_DUST, _DUST_SHARE = 200, 0.002


@dataclass(frozen=True)
class Bare:
    # skin: the closed shape without its tubes. points: of the same shape with only as many
    # triangles as the engine needs; plain: these points without the small relief.
    skin: Mesh
    points: numpy.ndarray
    plain: numpy.ndarray
    triangles: numpy.ndarray
    tubes: list[Tube]


def without_tubes(raw: Mesh, clean: Mesh, count: int, scene: bpy.types.Scene) -> Bare | None:
    # raw: the mesh as it was given. clean: its surface made clean. Nothing where the shape has no
    # thin tubes, is open or is made of tubes.
    quad = quad_side(*clean, count)
    points, triangles = raw
    normals = corner_normals(points, triangles)
    lines = without_details(tube_lines(points, normals, quad), quad)
    if not lines or (counted_edges(triangles)[1] == 1).any():
        return None
    walls = Cells(points, quad)
    tubes = [tube_of(line, points, normals, walls) for line in lines]
    scars = _Scars(raw, clean, numpy.concatenate([balls_in(tube) for tube in tubes]), quad)
    if scars.other_walls.mean() < _LEAST_BODY:
        return None
    quads = dense_quads(count)
    cell = _CELL * quad_side(*clean, quads)
    skin = scars.closed(cell)
    points, triangles = reduced(*skin, plain_triangles(quads), scene)
    plain = without_relief(Surface.of(points, triangles), 4 * cell).points
    return Bare(skin, points.astype(numpy.float32), plain, triangles.astype(numpy.int32), tubes)


def corner_normals(points: numpy.ndarray, triangles: numpy.ndarray) -> numpy.ndarray:
    a, b, c = (points[corner] for corner in triangles.T)
    across = cross(b - a, c - a)
    return unit(sum(vertex_sum(len(points), corner, across) for corner in triangles.T))


class _Scars:
    # The places of a shape where its tubes are taken off.
    def __init__(self, raw: Mesh, clean: Mesh, balls: numpy.ndarray, quad: float) -> None:
        # balls: they fill the tubes.
        self._raw, self._clean, self._balls, self._quad = raw, clean, balls, quad
        self._reach = _REACH * quad
        self._wider = balls * [1, 1, 1, _WIDER] + [0, 0, 0, _ROOM * quad]
        points, triangles = raw
        away, in_radii = self._from_tubes(points)
        self.other_walls = (in_radii > _OTHER_WALL)[triangles].all(axis=1)
        near = (away < self._reach + 0.9 * quad)[triangles].any(axis=1)
        self._staying = self.other_walls & near

    def _from_tubes(self, points: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
        # How far each point is from the wall of the nearest tube, and from the middle of one in its
        # radii.
        cells = Cells(points, 2 * self._quad)
        return cells.from_balls(self._balls[::2], self._reach + self._quad)

    def closed(self, cell: float) -> Mesh:
        # The whole shape without the tubes, in triangles.
        solid = Solid(*self._raw, self._staying)
        points, quads = _bodies(*skin_without(solid, self._clean, self._wider, cell, self._reach))
        edges = quad_edges(quads)
        scar = self._covered(points, cell)
        points = self._on_walls(points, quads, edges, scar, cell)
        for _ in range(25):
            points[scar] += 0.5 * (neighbour_mean(points, edges) - points)[scar]
        return points, halves(quads)

    def _covered(self, points: numpy.ndarray, cell: float) -> numpy.ndarray:
        covered, cells = numpy.zeros(len(points), dtype=bool), Cells(points, 2 * self._quad)
        for *middle, radius in self._wider[::2]:
            covered[cells.within(middle, radius + 0.5 * cell)] = True
        return covered

    def _on_walls(
        self,
        points: numpy.ndarray,
        quads: numpy.ndarray,
        edges: numpy.ndarray,
        scar: numpy.ndarray,
        cell: float,
    ) -> numpy.ndarray:
        # Beside the scars every point goes back onto the wall it was made from, and what has none
        # goes the way of the points round it.
        facing, moves = quad_vertex_normals(points, quads), numpy.zeros_like(points)
        held = numpy.zeros(len(points), dtype=bool)
        near = self._from_tubes(points)[0] < 0.8 * self._reach
        walls = (self._raw[0], self._raw[1][self._staying])
        for beside, wall in ((~scar & near, walls), (~scar & ~near, self._clean)):
            chosen = numpy.flatnonzero(beside)
            if not len(chosen) or not len(wall[1]):
                continue
            places, ways, _, away = triangle_tree(*wall).nearest(points[chosen])
            found = (away <= _NEAR_WALL * cell) & (dots(ways, facing[chosen]) > 0.6)
            moves[chosen[found]] = places[found] - points[chosen[found]]
            held[chosen[found]] = True
        for _ in range(12):
            moves = numpy.where(held[:, None], moves, neighbour_mean(moves, edges))
        return points + moves


def _bodies(points: numpy.ndarray, quads: numpy.ndarray) -> Mesh:
    # Without the parts that hung on a tube alone, dust and the rooms inside a body.
    part = connected_labels(len(points), *quad_edges(quads).T)[quads[:, 0]]
    count = numpy.bincount(part)
    corners = points[quads]
    volume = numpy.bincount(part, dots(quad_across(corners), corners.mean(axis=1)))
    large = count >= max(_DUST, _DUST_SHARE * len(quads))
    kept = large & (volume * volume[count.argmax()] > 0)
    used, quads = numpy.unique(quads[kept[part]], return_inverse=True)
    return points[used], quads.reshape(-1, 4)
