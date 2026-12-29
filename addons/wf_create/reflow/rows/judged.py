# How good each quad of a mesh is to the eye.
from dataclasses import dataclass

import numpy

from ...services.surface_grid import Grid, lengths_of
from ...services.surface_topology import quad_vertex_normals, unit
from ..quad_mesh import QuadMesh

# Two vertices in one place leave an edge without a length: it is as bad as they come.
_SHORTEST = 1e-15


@dataclass(frozen=True)
class QuadMarks:
    # In degrees: how far its worst corner is from a right angle, and how much an edge of it turns
    # where it goes straight on.
    slant: numpy.ndarray
    bend: numpy.ndarray
    # How many times longer: one edge than the next one straight on, and one side than the opposite.
    jump: numpy.ndarray
    taper: numpy.ndarray


def judged(mesh: QuadMesh) -> QuadMarks:
    grid = Grid.of(mesh.quads, len(mesh.points))
    side = numpy.flatnonzero(grid.straight_on >= 0)
    after = grid.straight_on[side]
    lengths = numpy.maximum(lengths_of(mesh.points, grid), _SHORTEST)
    edge = grid.edge.ravel()
    jump = numpy.abs(numpy.log(lengths[edge[side]] / lengths[edge[after]]))
    normals = quad_vertex_normals(mesh.points, mesh.quads)[grid.end[side]]
    ways = [
        _within(mesh.points[grid.end[each]] - mesh.points[grid.start[each]], normals)
        for each in (side, after)
    ]
    bend = _degrees((unit(ways[0]) * unit(ways[1])).sum(axis=1))
    corners = mesh.points[mesh.quads]
    ahead, behind = (
        numpy.roll(corners, -1, axis=1) - corners,
        numpy.roll(corners, 1, axis=1) - corners,
    )
    ahead_long, behind_long = (numpy.linalg.norm(way, axis=2) for way in (ahead, behind))
    angles = _degrees((ahead * behind).sum(axis=2) / (ahead_long * behind_long + 1e-12))
    sides = numpy.maximum(ahead_long, _SHORTEST)
    opposite = numpy.abs(numpy.log(sides[:, :2] / sides[:, 2:])).max(axis=1)
    worst = [_worst(values, (side // 4, after // 4), len(mesh.quads)) for values in (bend, jump)]
    return QuadMarks(
        numpy.abs(angles - 90).max(axis=1), worst[0], numpy.exp(worst[1]), numpy.exp(opposite)
    )


def _within(ways: numpy.ndarray, normals: numpy.ndarray) -> numpy.ndarray:
    return ways - (ways * normals).sum(axis=1)[:, None] * normals


def _degrees(cosines: numpy.ndarray) -> numpy.ndarray:
    return numpy.degrees(numpy.arccos(numpy.clip(cosines, -1, 1)))


def _worst(
    values: numpy.ndarray, owners: tuple[numpy.ndarray, numpy.ndarray], count: int
) -> numpy.ndarray:
    worst = numpy.zeros(count)
    for owner in owners:
        numpy.maximum.at(worst, owner, values)
    return worst
