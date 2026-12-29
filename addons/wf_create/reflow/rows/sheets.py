# Thin sheets of a mesh, such as cloth or a flap: the quads whose other wall is near.
from dataclasses import dataclass, field

import numpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from ...services.surface_grid import Grid
from ..quad_mesh import QuadMesh
from ..vectors import soft_unit

# In quads: how thin a sheet is, how thick a wall is that is surely none, and how deep under the
# surface the look for the other wall begins.
_THIN, _THICK, _SKIN = 2.0, 3.0, 0.05
# The other wall looks the other way, by the cosine.
_OPPOSITE = -0.3
# Nothing behind.
_SOLID = 99.0
# The least quads of a sheet.
_FEWEST = 40
_EDGE_ROUNDS = 3


@dataclass(frozen=True)
class Sheets:
    grid: Grid
    # Of each quad.
    middles: numpy.ndarray
    normals: numpy.ndarray
    beside: list[list[int]]
    # The quads of each sheet, in the order they were met.
    found: list[list[int]]


@dataclass
class Thickness:
    # How far the wall behind each quad is, in quads. What was measured holds until a quad moves.
    tree: BVHTree
    quad: float
    _known: dict[tuple[bytes, bytes], float] = field(default_factory=dict)

    def of(self, middles: numpy.ndarray, normals: numpy.ndarray) -> numpy.ndarray:
        found = numpy.empty(len(middles))
        for i, (middle, normal) in enumerate(zip(middles, normals, strict=True)):
            key = middle.tobytes(), normal.tobytes()
            if key not in self._known:
                self._known[key] = self._behind(middle, normal)
            found[i] = self._known[key]
        return found

    def _behind(self, middle: numpy.ndarray, normal: numpy.ndarray) -> float:
        place = numpy.array(self.tree.find_nearest(middle)[0])
        start = Vector(place - normal * self.quad * _SKIN)
        hit, facing, _, distance = self.tree.ray_cast(start, Vector(-normal))
        if hit is None or facing @ Vector(normal) >= _OPPOSITE:
            return _SOLID
        return distance / self.quad


def sheets_of(mesh: QuadMesh, thickness: Thickness) -> Sheets:
    points, quads = mesh.points, mesh.quads
    grid = Grid.of(quads, len(points))
    middles, normals = points[quads].mean(axis=1), quad_normals(mesh)
    behind = thickness.of(middles, normals)
    beside = _beside(grid)
    thin = behind < _THIN
    # The quads of the thin wall itself look sideways. They belong to the sheet when enough of
    # their neighbours do.
    for _ in range(_EDGE_ROUNDS):
        around = numpy.bincount(grid.edge.ravel(), numpy.repeat(thin, 4), len(grid.pairs))
        neighbours = around[grid.edge].sum(axis=1) - 4 * thin
        thin = thin | (neighbours >= 3) | ((behind > _THICK) & (neighbours >= 2))
    found = [piece for piece in _pieces(thin, beside) if len(piece) >= _FEWEST]
    return Sheets(grid, middles, normals, beside, found)


def quad_normals(mesh: QuadMesh) -> numpy.ndarray:
    a, b, c, d = mesh.points[mesh.quads].transpose(1, 0, 2)
    return soft_unit(numpy.cross(c - a, d - b))


def _beside(grid: Grid) -> list[list[int]]:
    sides = grid.across.reshape(-1, 4).tolist()
    return [[side // 4 for side in own if side >= 0] for own in sides]


def _pieces(chosen: numpy.ndarray, beside: list[list[int]]) -> list[list[int]]:
    # The chosen quads that hang together over their edges.
    left = chosen.tolist()
    pieces = []
    for first in numpy.flatnonzero(chosen).tolist():
        if not left[first]:
            continue
        left[first] = False
        waiting, piece = [first], []
        while waiting:
            quad = waiting.pop()
            piece.append(quad)
            for other in beside[quad]:
                if left[other]:
                    left[other] = False
                    waiting.append(other)
        pieces.append(piece)
    return pieces
