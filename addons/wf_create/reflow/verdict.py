# How wrong a finished mesh is, to choose between two of the same shape. Everything is counted in
# per cent, so that it can be added: what of the shape is lost, what lies where the shape has
# nothing, and what is wrong with the quads themselves.
from functools import cached_property

import numpy
from mathutils.bvhtree import BVHTree

from ..services.surface_grid import Grid
from ..services.surface_topology import connected_labels, face_normals, halves
from .crossing import crossing_quads
from .faults import faults
from .quad_mesh import QuadMesh

_PLACES, _SEED = 20_000, 1
# In quads: what is farther away than this is lost.
_LOST = 0.5
# In degrees and as a proportion: quads that are slanted, and those that are squeezed.
_SLANTED, _SQUEEZED = 45, 2.5
_REGULAR = 4
# The number of quads may be off by so many per cent.
_FREE_COUNT = 5
_HOLES_WEIGH, _SHAPE_WEIGHS = 2.0, 0.5


class Verdict:
    def __init__(
        self, points: numpy.ndarray, triangles: numpy.ndarray, count: int, rims: numpy.ndarray
    ) -> None:
        # `rims`: places on the borders of the shape.
        self._points, self._triangles = points, triangles
        self._count, self._rims = count, rims
        areas = face_normals(points, triangles)[1]
        # The same for every mesh of this shape, whatever its own quads are like.
        self._quad = float(numpy.sqrt(areas.sum() / count))
        random = numpy.random.default_rng(_SEED)
        chosen = random.choice(len(triangles), _PLACES, p=areas / areas.sum())
        self._places = points[triangles[chosen]].mean(axis=1).tolist()

    @cached_property
    def _tree(self) -> BVHTree:
        # Some seconds for a million triangles.
        return BVHTree.FromPolygons(self._points.tolist(), self._triangles.tolist())

    def torn(self, mesh: QuadMesh) -> float:
        # Only what no shape excuses: parts that are lost, holes, folds and crossings.
        quads = len(mesh.quads)
        found = faults(mesh, self._rims)
        crossing = {quad for pair in self._crossing_itself(mesh) for quad in pair}
        wrong = _HOLES_WEIGH * found.open + found.folds + len(crossing)
        return self._lost(mesh) + 100 * wrong / quads

    def wrong(self, mesh: QuadMesh, *, strays: bool = True) -> float:
        # `strays`: whether to look for quads where the shape has nothing.
        beside = self._strays(mesh) if strays else 0.0
        quads = _slanted(mesh) + _squeezed(mesh) + _irregular(mesh)
        off = max(0.0, 100 * abs(len(mesh.quads) / self._count - 1) - _FREE_COUNT)
        return self.torn(mesh) + beside + _SHAPE_WEIGHS * (quads + off)

    def _lost(self, mesh: QuadMesh) -> float:
        tree = BVHTree.FromPolygons(mesh.points.tolist(), halves(mesh.quads).tolist())
        return self._far(tree, self._places)

    def _strays(self, mesh: QuadMesh) -> float:
        return self._far(self._tree, mesh.points[mesh.quads].mean(axis=1).tolist())

    def _far(self, tree: BVHTree, places: list[list[float]]) -> float:
        away = numpy.array([tree.find_nearest(place)[3] for place in places])
        return 100 * float((away > _LOST * self._quad).mean())

    def _crossing_itself(self, mesh: QuadMesh) -> list[tuple[int, int]]:
        # Pieces that go into each other do so in the shape as well.
        beside = numpy.concatenate((mesh.quads[:, :2], mesh.quads[:, 1:3], mesh.quads[:, 2:]))
        piece = connected_labels(len(mesh.points), *beside.T)[mesh.quads[:, 0]]
        return [pair for pair in crossing_quads(mesh) if piece[pair[0]] == piece[pair[1]]]


def _sides(mesh: QuadMesh) -> tuple[numpy.ndarray, numpy.ndarray]:
    corners = mesh.points[mesh.quads]
    ways = numpy.roll(corners, -1, axis=1) - corners
    lengths = numpy.linalg.norm(ways, axis=2) + 1e-12
    return ways / lengths[:, :, None], lengths


def _slanted(mesh: QuadMesh) -> float:
    ways, _ = _sides(mesh)
    cosines = -(ways * numpy.roll(ways, 1, axis=1)).sum(axis=2)
    angles = numpy.degrees(numpy.arccos(numpy.clip(cosines, -1, 1)))
    return 100 * float((numpy.abs(angles - 90).max(axis=1) > _SLANTED).mean())


def _squeezed(mesh: QuadMesh) -> float:
    _, lengths = _sides(mesh)
    width, height = lengths[:, 0] + lengths[:, 2], lengths[:, 1] + lengths[:, 3]
    return 100 * float((numpy.maximum(width / height, height / width) > _SQUEEZED).mean())


def _irregular(mesh: QuadMesh) -> float:
    grid = Grid.of(mesh.quads, len(mesh.points))
    used = numpy.bincount(mesh.quads.ravel(), minlength=len(mesh.points))
    rim = numpy.zeros(len(mesh.points), dtype=bool)
    rim[grid.pairs[grid.uses == 1]] = True
    return 100 * float(((used != _REGULAR) & (used > 0) & ~rim).sum() / (used > 0).sum())
