# Keeps the two walls of a thin plate from going through each other: a flat quad cuts a round wall
# short, and what is behind it shows in front.
import ctypes
import weakref

import numpy

from ...services.surface_topology import grown, neighbour_mean, quad_vertex_normals
from ..native import LIBRARY, THREADS, address, as_doubles, as_indices, folded_points
from ..quad_mesh import QuadMesh, edges_of, median_edge

_ROUNDS = 24
# In quads: how much room is left between the walls, and the farthest a vertex may go.
_ROOM, _LEAST, _FARTHEST = 0.04, 0.01, 0.4
# How much of its move a vertex shares with the ones around it.
_SHARED = 0.5
# How often the quads that turned over go back, with those that turn over because of it.
_BACK_ROUNDS = 8


def plates_apart(mesh: QuadMesh) -> numpy.ndarray:
    # Where the vertices go: both walls move out, each the way it faces, by half of what they are
    # too close.
    points, quads = mesh.points, mesh.quads
    plates, edges, quad = _Plates(quads), edges_of(quads), median_edge(mesh)
    ways, folds = quad_vertex_normals(points, quads), folded_points(mesh)
    moved, stuck = numpy.zeros(len(points)), numpy.zeros(len(points), dtype=bool)
    best, fewest, placed = points, None, points
    for _ in range(_ROUNDS):
        corners, depth = plates.crossings(placed, placed - _ROOM * quad * ways)
        if fewest is None or len(depth) < fewest:
            best, fewest = placed, len(depth)
        if not len(depth):
            break
        step = numpy.zeros(len(points))
        numpy.maximum.at(step, corners.ravel(), numpy.repeat(depth / 2 + _LEAST * quad, 6))
        step = numpy.maximum(step, _SHARED * neighbour_mean(step[:, None], edges)[:, 0])
        moved = numpy.minimum(moved + step, _FARTHEST * quad)
        for spread in range(_BACK_ROUNDS):
            moved[stuck] = 0
            placed = points + moved[:, None] * ways
            folded = folded_points(QuadMesh(placed, quads)) & ~folds
            if not folded.any():
                break
            stuck |= grown(folded, edges, spread)
        else:
            return best
    return best


class _Plates:
    def __init__(self, quads: numpy.ndarray) -> None:
        quads = as_indices(quads)
        self._triangles = numpy.concatenate((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))
        self._plates = ctypes.c_void_p(LIBRARY.plates_new(len(quads), address(quads)))
        weakref.finalize(self, LIBRARY.plates_free, self._plates)

    def crossings(
        self, points: numpy.ndarray, thinner: numpy.ndarray
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        # The corners of the two triangles of each crossing, and how deep it is once the plate is
        # thinner. As it is too, because the walls of a very thin one have changed places by then.
        corners = points[self._triangles]
        normals = numpy.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        normals /= numpy.maximum(numpy.linalg.norm(normals, axis=1), 1e-30)[:, None]
        places = map(address, (as_doubles(points), as_doubles(thinner), as_doubles(normals)))
        count = LIBRARY.plates_crossings(self._plates, *places, THREADS)
        pairs = numpy.empty((count, 2), dtype=numpy.int32)
        LIBRARY.plates_pairs(self._plates, address(pairs))
        inside = thinner[self._triangles]
        depths = [
            ((inside[there] - inside[here, :1]) * normals[here, None]).sum(axis=2).max(axis=1)
            for here, there in (pairs.T, pairs.T[::-1])
        ]
        return self._triangles[pairs], numpy.maximum(numpy.minimum(*depths), 0)
