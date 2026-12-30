# Keeps the two walls of a thin plate from going through each other: a flat quad cuts a round wall
# short, and what is behind it shows in front.
from collections.abc import Callable

import numpy

from .surface_fit import folded_vertices
from .surface_topology import (
    face_normals,
    grown,
    halves,
    neighbour_mean,
    quad_edges,
    quad_vertex_normals,
    triangle_tree,
)

_ROUNDS = 24
# As a cosine: two walls face away from each other, and a fold of the same one does not.
_AWAY = -0.2
# In quads: how much room is left between the walls, and the farthest a vertex may go.
_ROOM, _LEAST, _FARTHEST = 0.04, 0.01, 0.4
# How much of its move a vertex shares with the ones around it.
_SHARED = 0.5
# How often the quads that turned over go back, with those that turn over because of it.
_BACK_ROUNDS = 8


def walls_apart(
    points: numpy.ndarray,
    quads: numpy.ndarray,
    hold: Callable[[numpy.ndarray], numpy.ndarray],
) -> numpy.ndarray:
    # Both walls move out, each the way it faces, by half of what they are too close.
    triangles, edges = halves(quads), quad_edges(quads)
    side = float(numpy.median(numpy.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)))
    ways, folds = quad_vertex_normals(points, quads), folded_vertices(points, quads)
    moved, stuck = numpy.zeros(len(points)), numpy.zeros(len(points), dtype=bool)
    best, fewest, placed = points, None, points
    for _ in range(_ROUNDS):
        pairs, depth = _crossings(placed, placed - _ROOM * side * ways, triangles)
        if fewest is None or len(pairs) < fewest:
            best, fewest = placed, len(pairs)
        if not len(pairs):
            break
        step = numpy.zeros(len(points))
        numpy.maximum.at(step, triangles[pairs].ravel(), numpy.repeat(depth / 2 + _LEAST * side, 6))
        step = numpy.maximum(step, _SHARED * neighbour_mean(step[:, None], edges)[:, 0])
        moved = numpy.minimum(moved + step, _FARTHEST * side)
        for spread in range(_BACK_ROUNDS):
            moved[stuck] = 0
            placed = hold(points + moved[:, None] * ways)
            folded = folded_vertices(placed, quads) & ~folds
            if not folded.any():
                break
            stuck |= grown(folded, edges, spread)
        else:
            return best
    return best


def _crossings(
    points: numpy.ndarray, thinner: numpy.ndarray, triangles: numpy.ndarray
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The triangles of two walls that go through each other, and how deep once the plate is thinner.
    # As they are too, because the walls of a very thin one have changed places by then.
    trees = [triangle_tree(places, triangles) for places in (points, thinner)]
    pairs = numpy.array([pair for tree in trees for pair in tree.overlap(tree)], dtype=int)
    pairs = pairs.reshape(-1, 2)
    pairs = numpy.unique(pairs[pairs[:, 0] < pairs[:, 1]], axis=0)
    one, other = triangles[pairs].transpose(1, 0, 2)
    pairs = pairs[~(one[:, :, None] == other[:, None]).any(axis=(1, 2))]
    facing = face_normals(points, triangles)[0]
    pairs = pairs[(facing[pairs[:, 0]] * facing[pairs[:, 1]]).sum(axis=1) < _AWAY]
    corners = thinner[triangles]
    depths = [
        ((corners[there] - corners[here, :1]) * facing[here, None]).sum(axis=2).max(axis=1)
        for here, there in (pairs.T, pairs.T[::-1])
    ]
    return pairs, numpy.maximum(numpy.minimum(*depths), 0)
