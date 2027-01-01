# Rows evened round new rings: every quad pulls its corners to the square closest to it, the small
# ones more.
import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy

from ...services.surface_loops import on_edges
from ...services.surface_topology import grown, quad_vertex_normals, vertex_sum
from ..quad_mesh import QuadMesh, edges_of
from ..vectors import unit
from .ground import Ground

_STEP, _LAY_EVERY = 0.8, 8
# In quads: how far off the surface a vertex may be when it is laid on it again.
_OFF = 2
# An edge of the shape is as sharp close to a vertex as farther out, a limb with few quads round it
# is not: how far towards the middles of its quads to look, and as a cosine how far the surface
# there turns from its mean.
_CLOSE, _EDGE = 0.25, 0.9
_LEAST = 1e-20


@dataclass(frozen=True)
class Squares:
    # The closest square or box of each quad, its size from the middle to a corner, and how far the
    # quad is from it as a share of that.
    corners: numpy.ndarray
    size: numpy.ndarray
    off: numpy.ndarray


def squared(  # noqa: PLR0913, PLR0917 - what moves, how far and what holds it
    mesh: QuadMesh,
    free: numpy.ndarray,
    ground: Ground,
    rounds: int,
    keep: Callable[[numpy.ndarray], None] = lambda _: None,
    longer: numpy.ndarray | None = None,
) -> numpy.ndarray:
    # Where the vertices go. free: from 0 to 1, how much of its way each one goes. keep: puts those
    # of them back that have to stay on a line. longer: how many times as long as its second side
    # the first one of each quad should be, where not all of them are to be square.
    points, count, moving = mesh.points.copy(), len(mesh.points), numpy.flatnonzero(free)
    if not len(moving):
        return points
    touched, share = (free[mesh.quads] > 0).any(axis=1), free[moving, None]
    quads = mesh.quads[touched]
    closest = squares_of if longer is None else partial(boxes_of, longer=longer[touched])
    for number in range(rounds):
        squares = closest(points[quads])
        pull = numpy.repeat(1 / squares.size, 4)
        total = vertex_sum(count, quads.ravel(), squares.corners.reshape(-1, 3) * pull[:, None])
        weight = numpy.bincount(quads.ravel(), pull, count)
        wanted = share * total[moving] / weight[moving, None] + (1 - share) * mesh.points[moving]
        points[moving] += _STEP * (wanted - points[moving])
        keep(points)
        if number % _LAY_EVERY == _LAY_EVERY - 1:
            facing = quad_vertex_normals(points, quads)[moving]
            points[moving] = ground.walls.nearest(points[moving], facing, _OFF * ground.quad)[0]
    return points


def squares_of(quads: numpy.ndarray) -> Squares:
    # quads: the places of their corners.
    middle = quads.mean(axis=1, keepdims=True)
    ways = quads - middle
    up = numpy.cross(ways[:, 2] - ways[:, 0], ways[:, 3] - ways[:, 1])
    up /= numpy.linalg.norm(up, axis=1, keepdims=True) + _LEAST
    # Each corner turned back to the first one.
    first = ways[:, 0] - ways[:, 2] - numpy.cross(up, ways[:, 1] - ways[:, 3])
    first = (first - (first * up).sum(axis=1, keepdims=True) * up) / 4
    second = numpy.cross(up, first)
    square = numpy.stack((first, second, -first, -second), axis=1)
    size = numpy.linalg.norm(first, axis=1) + _LEAST
    off = ((ways - square) ** 2).sum(axis=(1, 2)) / (4 * size**2)
    return Squares(middle + square, size, off)


def boxes_of(quads: numpy.ndarray, longer: numpy.ndarray) -> Squares:
    middle = quads.mean(axis=1, keepdims=True)
    ways = quads - middle
    up = unit(numpy.cross(ways[:, 2] - ways[:, 0], ways[:, 3] - ways[:, 1]))
    high = numpy.sqrt(2 / (1 + longer**2))
    along = (longer * high)[:, None] * [-1, 1, 1, -1]
    beside = high[:, None] * [-1, -1, 1, 1]
    first = (along[..., None] * ways).sum(axis=1)
    first -= numpy.cross(up, (beside[..., None] * ways).sum(axis=1))
    first = (first - (first * up).sum(axis=1, keepdims=True) * up) / 8
    second = numpy.cross(up, first)
    box = along[..., None] * first[:, None] + beside[..., None] * second[:, None]
    size = math.sqrt(2) * numpy.linalg.norm(first, axis=1) + _LEAST
    off = ((ways - box) ** 2).sum(axis=(1, 2)) / (4 * size**2)
    return Squares(middle + box, size, off)


def rows_from(mesh: QuadMesh, vertices: numpy.ndarray, most: int) -> numpy.ndarray:
    # How many rows from the nearest of these each vertex is, at most so many.
    pairs = edges_of(mesh.quads)
    rows, reached = numpy.full(len(mesh.points), most), numpy.zeros(len(mesh.points), dtype=bool)
    reached[vertices] = True
    rows[reached] = 0
    for row in range(1, most):
        after = grown(reached, pairs)
        rows[after & ~reached] = row
        reached = after
    return rows


def firm_vertices(mesh: QuadMesh, ground: Ground) -> numpy.ndarray:
    # Those on the rim of the quads and on the edges of the shape.
    vertices, count = mesh.quads.ravel(), len(mesh.points)
    beside = numpy.bincount(edges_of(mesh.quads).ravel(), minlength=count)
    on_rim = numpy.flatnonzero(beside != numpy.bincount(vertices, minlength=count))
    corners = mesh.points[mesh.quads]
    close = corners + _CLOSE * (corners.mean(axis=1, keepdims=True) - corners)
    facing = ground.walls.nearest(close.reshape(-1, 3))[1]
    mean = unit(vertex_sum(count, vertices, facing))
    turned = vertices[(facing * mean[vertices]).sum(axis=1) < _EDGE]
    return numpy.unique(numpy.concatenate((on_rim, turned, on_edges(mesh.points, mesh.quads))))
