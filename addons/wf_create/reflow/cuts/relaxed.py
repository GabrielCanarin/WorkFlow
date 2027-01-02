# The rows beside a cut once its vertices have their places: the way these went is shared with the
# vertices around them, and then the quads find back to good shapes.
import math
from dataclasses import dataclass

import numpy

from ...services.polylines import point_tree
from ...services.surface_fit import folded_vertices
from ...services.surface_grid import Grid
from ...services.surface_topology import (
    Walls,
    grown,
    neighbour_mean,
    quad_vertex_normals,
    vertex_sum,
)
from ..quad_mesh import QuadMesh
from ..rings.squared import firm_vertices, rows_from, squared
from .borders import Part

# In quads and in rows from the cut: up to where all vertices are free to move, and from where they
# stay.
_NEAR, _FARTHEST = 5.0, 8.0
# In rows and quads: a vertex on an edge of the shape moves too when it is so close to a vertex of
# the cut that goes farther than this.
_CLOSE, _FAR = 3, 1.0
_SHARE_ROUNDS, _ROUNDS, _OPEN_ROUNDS = 150, 160, 60
# Rows that lie close stay closer than others: from 0, where every quad is to be square, to 1, where
# it keeps its proportions, and how many times as long as wide one may be.
_AS_BEFORE, _LONGEST = 0.5, 4.0
# In quads: how far from the surface a vertex may be when it is laid on it, and the shortest edge.
_OFF, _SHORTEST = 2.0, 1e-3


@dataclass(frozen=True)
class _Cloth:
    walls: Walls
    quad: float

    def laid(self, mesh: QuadMesh, moving: numpy.ndarray) -> QuadMesh:
        points = mesh.points.copy()
        facing = quad_vertex_normals(points, mesh.quads)[moving]
        points[moving] = self.walls.nearest(points[moving], facing, _OFF * self.quad)[0]
        return QuadMesh(points, mesh.quads)


def relaxed(part: Part, rim: numpy.ndarray, places: numpy.ndarray, walls: Walls) -> QuadMesh:
    # places: where the vertices of the rim go.
    mesh, cloth = part.mesh, _Cloth(walls, part.quad)
    grid, ways = Grid.of(mesh.quads, len(mesh.points)), places - mesh.points[rim]
    free = _free(mesh, rim, ways, cloth)
    away = numpy.zeros_like(mesh.points)
    away[rim] = ways
    shared = QuadMesh(mesh.points + _shared(mesh, grid, away, free, cloth), mesh.quads)
    shared = cloth.laid(shared, numpy.flatnonzero(free))
    points = squared(shared, free, cloth, _ROUNDS, longer=_proportions(shared))
    return _opened(QuadMesh(points, mesh.quads), grid, cloth)


def _free(mesh: QuadMesh, rim: numpy.ndarray, ways: numpy.ndarray, cloth: _Cloth) -> numpy.ndarray:
    # How much of its way each vertex goes.
    nearest, away = point_tree(mesh.points[rim]).nearest(mesh.points)
    rows = rows_from(mesh, rim, math.ceil(_FARTHEST))
    # What is beside the cut may be another thing, as the next link of a chain is.
    free = numpy.interp(numpy.maximum(away / cloth.quad, rows), (_NEAR, _FARTHEST), (1.0, 0.0))
    firm = firm_vertices(mesh, cloth)
    far = numpy.linalg.norm(ways, axis=1) > _FAR * cloth.quad
    close = rows[firm] < _CLOSE
    free[firm[~close | ~far[nearest[firm]]]] = 0
    free[rim] = 0
    free[numpy.bincount(mesh.quads.ravel(), minlength=len(free)) == 0] = 0
    return free


def _shared(
    mesh: QuadMesh, grid: Grid, away: numpy.ndarray, free: numpy.ndarray, cloth: _Cloth
) -> numpy.ndarray:
    # Every free vertex goes as far as those around it do on the mean, the close ones first.
    count, moving, (first, second) = len(away), numpy.flatnonzero(free), grid.pairs.T
    lengths = numpy.linalg.norm(mesh.points[first] - mesh.points[second], axis=1)
    pull = 1 / numpy.maximum(lengths, _SHORTEST * cloth.quad)
    whole = numpy.bincount(grid.pairs.ravel(), numpy.repeat(pull, 2), count)[moving]
    share = (free[moving] / whole)[:, None]
    for _ in range(_SHARE_ROUNDS):
        around = vertex_sum(count, first, pull[:, None] * away[second])
        around += vertex_sum(count, second, pull[:, None] * away[first])
        away[moving] = share * around[moving]
    return away


def _proportions(mesh: QuadMesh) -> numpy.ndarray:
    first, second, third, fourth = mesh.points[mesh.quads].transpose(1, 0, 2)
    along = numpy.linalg.norm(second - first + third - fourth, axis=1)
    beside = numpy.linalg.norm(fourth - first + third - second, axis=1)
    longer = along / numpy.maximum(beside, _SHORTEST * along.max())
    return numpy.clip(longer, 1 / _LONGEST, _LONGEST) ** _AS_BEFORE


def _opened(mesh: QuadMesh, grid: Grid, cloth: _Cloth) -> QuadMesh:
    # What is still folded opens by going to the middle of its neighbours. On something thin that
    # can fold more than it opens, so the best one counts.
    best, fewest = mesh, math.inf
    for turn in range(_OPEN_ROUNDS):
        folded = folded_vertices(mesh.points, mesh.quads)
        if folded.sum() < fewest:
            best, fewest = mesh, folded.sum()
        if not fewest:
            break
        moving = numpy.flatnonzero(grown(folded, grid.pairs, 1 + turn // 10) & ~grid.border)
        points = mesh.points.copy()
        beside = neighbour_mean(points, grid.pairs)
        points[moving] = (points[moving] + beside[moving]) / 2
        mesh = cloth.laid(QuadMesh(points, mesh.quads), moving)
    return best
