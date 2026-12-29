# After the finish: a vertex that was caught by the wall behind its own, such as cloth over a plate,
# comes out again, and the last folded quads and crossing walls are put right where they are.
from collections.abc import Iterator

import numpy
from mathutils.bvhtree import BVHTree

from ...services.surface_grid import Grid
from ...services.surface_topology import neighbour_lists, quad_vertex_normals
from ..native import folded_points
from ..quad_mesh import QuadMesh, median_edge
from ..shape import Shape
from .untangled import untangled
from .walls import Walls

_ROUNDS = 6
# In quads: how far inside of its neighbours a vertex is that was caught.
_CAUGHT = 0.4
# In quads: how far in front of the neighbours the look for its own wall begins, and how long it is.
_IN_FRONT, _LOOK, _PAST = 1.5, 3, 1e-5
_SAME_WAY = 0.5
# The way to its own wall is at most this part of the way to where it is.
_NEARER = 0.55
_BACK_ROUNDS = 20
_OPEN_ROUNDS = 6
# How far past the line between its neighbours a corner that points into its quad may go, as a
# part of the way to it, and in quads how far at most.
_PAST_LINE = (0.05, 0.15, 0.3)
_FARTHEST = 0.6


def come_out(shape: Shape, before: QuadMesh, finished: QuadMesh, tree: BVHTree) -> QuadMesh:
    # `before`: the same quads as they were before the finish. `tree`: the triangles of the shape.
    # No vertex folds that was not folded.
    quad = median_edge(finished)
    grid = Grid.of(finished.quads, len(finished.points))
    points = _out_of_other_walls(finished, grid, tree, quad)
    points = _without_new_folds(finished, points, grid)
    mesh = _opened(QuadMesh(points, finished.quads), before.points, quad)
    if folded_points(mesh).any() or len(Walls(mesh.quads).crossings(mesh.points)):
        return untangled(mesh, shape.walls, quad)
    return mesh


def _out_of_other_walls(mesh: QuadMesh, grid: Grid, tree: BVHTree, quad: float) -> numpy.ndarray:
    points = mesh.points
    beside = [sorted(own) for own in neighbour_lists(len(points), grid.pairs)]
    for _ in range(_ROUNDS):
        normals = quad_vertex_normals(points, mesh.quads)
        inside = ((points - _middles(points, grid)) * normals).sum(axis=1) / quad
        points = points.copy()
        moved = False
        for vertex in numpy.argsort(inside).tolist():
            if inside[vertex] > -_CAUGHT:
                break
            middle = points[beside[vertex]].mean(axis=0)
            normal = normals[beside[vertex]].mean(axis=0)
            normal /= numpy.linalg.norm(normal) + 1e-12
            places = list(_walls_through(tree, middle, normal, quad))
            if not places:
                continue
            away = [numpy.linalg.norm(place - middle) for place in places]
            nearest = int(numpy.argmin(away))
            if away[nearest] <= _NEARER * numpy.linalg.norm(points[vertex] - middle):
                points[vertex] = places[nearest]
                moved = True
        if not moved:
            break
    return points


def _middles(points: numpy.ndarray, grid: Grid) -> numpy.ndarray:
    # The middle of the neighbours of each vertex.
    first, second = grid.pairs.T
    count = len(points)
    sums = [
        numpy.bincount(first, axis[second], count) + numpy.bincount(second, axis[first], count)
        for axis in points.T
    ]
    return numpy.stack(sums, axis=1) / numpy.maximum(grid.valence, 1)[:, None]


def _walls_through(
    tree: BVHTree, middle: numpy.ndarray, normal: numpy.ndarray, quad: float
) -> Iterator[numpy.ndarray]:
    # The walls of the shape across a place that look the same way.
    start, passed = middle + _IN_FRONT * quad * normal, 0.0
    while passed < _LOOK * quad:
        here = (start - normal * passed).tolist()
        place, facing, _, distance = tree.ray_cast(here, (-normal).tolist(), _LOOK * quad - passed)
        if place is None:
            return
        passed += distance + _PAST * quad
        if numpy.dot(facing, normal) > _SAME_WAY:
            yield numpy.array(place)


def _without_new_folds(mesh: QuadMesh, moved: numpy.ndarray, grid: Grid) -> numpy.ndarray:
    # What folds now goes back with its neighbours.
    folded, points = folded_points(mesh), moved.copy()
    for _ in range(_BACK_ROUNDS):
        fold = folded_points(QuadMesh(points, mesh.quads)) & ~folded
        if not fold.any():
            break
        fold[grid.pairs[fold[grid.pairs].any(axis=1)].ravel()] = True
        points[fold] = mesh.points[fold]
    return points


def _opened(mesh: QuadMesh, before: numpy.ndarray, quad: float) -> QuadMesh:
    # A quad that is still folded has a corner that points into it. That one goes to the far side of
    # the line between its two neighbours, or back to where it lay before the finish.
    folds = int(folded_points(mesh).sum())
    if not folds:
        return mesh
    walls = Walls(mesh.quads)
    crossings = len(walls.crossings(mesh.points))
    for _ in range(_OPEN_ROUNDS):
        at_start = folds
        for number, corner in _inward_corners(mesh):
            vertex, after, last, across = (
                int(mesh.quads[number, corner - 4 + i]) for i in (0, 1, 3, 2)
            )
            points = mesh.points
            line = (points[after] + points[last]) / 2
            places = [line + share * (line - points[across]) for share in _PAST_LINE]
            for place in (before[vertex], *places):
                if numpy.linalg.norm(place - points[vertex]) >= _FARTHEST * quad:
                    continue
                tried = points.copy()
                tried[vertex] = place
                now = int(folded_points(QuadMesh(tried, mesh.quads)).sum())
                if now < folds and len(walls.crossings(tried)) <= crossings:
                    folds, mesh = now, QuadMesh(tried, mesh.quads)
        if folds == at_start:
            break
    return mesh


def _inward_corners(mesh: QuadMesh) -> list[tuple[int, int]]:
    corners = mesh.points[mesh.quads]
    across = numpy.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])
    found = []
    for i in range(4):
        here = corners[:, i]
        turn = numpy.cross(corners[:, (i + 1) % 4] - here, corners[:, (i + 3) % 4] - here)
        found += [(number, i) for number in numpy.flatnonzero((turn * across).sum(axis=1) <= 0)]
    return found
