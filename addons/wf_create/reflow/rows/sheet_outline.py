# A thin sheet seen from the front: the plane it lies in, its two walls and its edge.
from collections.abc import Collection
from dataclasses import dataclass

import numpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from ..quad_mesh import QuadMesh
from ..shape import Shape
from ..vectors import soft_unit
from .sheets import Sheets, quad_normals

# In quads: how far round the sheet its walls are looked for, how near a quad they lie, and what a
# quad that looks the other way counts farther.
_ROUND, _NEAR, _OTHER_WAY = 1.5, 1.6, 1.5
_FACING = -0.2
_RINGS = 2
# In quads: the cells that the outline is found with. Then it is moved to the true edge by halves.
CELL = 0.14
_HALVES = 6
# In quads: how far inside the edge a vertex is put when there is no wall behind it any more.
_INSIDE = (0.1, 0.2, 0.35, 0.6, 1.0)
_WAY_REACH = 4


@dataclass(frozen=True)
class SheetPlane:
    middle: numpy.ndarray
    across: numpy.ndarray
    down: numpy.ndarray
    normal: numpy.ndarray
    # Farther than any place of the mesh.
    far: float

    def flat(self, places: numpy.ndarray) -> numpy.ndarray:
        away = places - self.middle
        return numpy.stack((away @ self.across, away @ self.down), axis=-1)

    def real(self, place: numpy.ndarray) -> numpy.ndarray:
        return self.middle + place[0] * self.across + place[1] * self.down


class SheetWalls:
    # Only the walls of this sheet, seen from both sides. `side`: 1 from the front, -1 from behind.
    def __init__(self, plane: SheetPlane, points: numpy.ndarray, triangles: numpy.ndarray) -> None:
        self.plane = plane
        self._tree = BVHTree.FromPolygons(points.tolist(), triangles.tolist())

    def seen(self, place: numpy.ndarray, side: int) -> numpy.ndarray | None:
        # The first wall at a place of the plane.
        start = self.plane.real(place) + side * self.plane.normal * self.plane.far * 0.5
        hit = self._tree.ray_cast(Vector(start), Vector(-side * self.plane.normal))[0]
        return None if hit is None else numpy.array(hit)

    def has(self, place: numpy.ndarray) -> bool:
        return self.seen(place, 1) is not None and self.seen(place, -1) is not None

    def nearest(self, place: numpy.ndarray) -> numpy.ndarray:
        return numpy.array(self._tree.find_nearest(place)[0])


def own_triangles(
    shape: Shape, mesh: QuadMesh, sheets: Sheets, inside: list[int], quad: float
) -> numpy.ndarray:
    # The triangles of the shape that are nearest to a quad of the sheet, or to one a little round
    # it, and look the same way.
    near = set(inside)
    for _ in range(_RINGS):
        near |= {other for number in near for other in sheets.beside[number]}
    corners = mesh.points[mesh.quads[inside]].reshape(-1, 3)
    low, high = corners.min(axis=0) - _ROUND * quad, corners.max(axis=0) + _ROUND * quad
    a, b, c = shape.points[shape.triangles].transpose(1, 0, 2)
    middles = shape.points[shape.triangles].mean(axis=1)
    facing, normals = soft_unit(numpy.cross(b - a, c - a)), quad_normals(mesh)
    chosen = numpy.flatnonzero(((middles > low) & (middles < high)).all(axis=1))
    tree = BVHTree.FromPolygons(mesh.points.tolist(), mesh.quads.tolist())
    own = []
    for number, middle in zip(chosen.tolist(), middles[chosen].tolist(), strict=True):
        found = tree.find_nearest_range(middle, _NEAR * quad)
        if not found:
            continue
        quads = [one[2] for one in found]
        away = numpy.array([one[3] for one in found])
        away[normals[quads] @ facing[number] <= _FACING] += _OTHER_WAY * quad
        if quads[int(away.argmin())] in near:
            own.append(number)
    return shape.triangles[own]


@dataclass(frozen=True)
class Edge:
    # The outline of a sheet in its plane, and how to put places of the plane onto its walls.
    walls: SheetWalls
    points: numpy.ndarray
    quad: float

    def lifted(self, place: numpy.ndarray, side: int) -> numpy.ndarray:
        # The wall there, or a little inside the edge, where there are both of them.
        found = None
        for inside in _INSIDE:
            nearest = int(numpy.argmin(numpy.linalg.norm(self.points - place, axis=1)))
            away = numpy.linalg.norm(self.points[nearest] - place)
            moved = place
            if away < inside * self.quad or inside > _INSIDE[0]:
                moved = self._inside(nearest, inside)
            found = self.walls.seen(moved, side)
            if found is not None:
                return found
        return self.walls.nearest(self.walls.plane.real(place))

    def _inside(self, number: int, share: float) -> numpy.ndarray:
        # From a point of the outline to the side where the sheet is, by a share of a quad.
        points = self.points
        way = points[(number + _WAY_REACH) % len(points)] - points[number - _WAY_REACH]
        out = soft_unit(numpy.array([way[1], -way[0]]))
        by = out * share * self.quad
        inner = points[number] - by
        return inner if self.walls.seen(inner, 1) is not None else points[number] + by


def edge_of(walls: SheetWalls, hanging: numpy.ndarray, quad: float) -> Edge | None:
    # `hanging`: the vertices of the sheet. None where its two walls lie nowhere behind each other.
    flat = walls.plane.flat(hanging)
    low, high = flat.min(axis=0) - quad, flat.max(axis=0) + quad
    cell = CELL * quad
    rows, columns = numpy.ceil((high - low) / cell).astype(int) + 3
    filled = numpy.zeros((rows, columns), dtype=bool)
    for i in range(1, rows - 1):
        for j in range(1, columns - 1):
            filled[i, j] = walls.has(low + cell * (numpy.array([i, j]) - 1))
    if not filled.any():
        return None
    corners = max(_loops(_largest(filled)), key=len)
    points = low + cell * (numpy.array(corners, dtype=float) - 1.5)
    return Edge(walls, _on_true_edge(walls, points, cell), quad)


def _largest(filled: numpy.ndarray) -> set[tuple[int, int]]:
    # The cells of the largest piece.
    left = set(zip(*(axis.tolist() for axis in numpy.nonzero(filled)), strict=True))
    largest: set[tuple[int, int]] = set()
    for first in sorted(left):
        if first not in left:
            continue
        left.discard(first)
        waiting, piece = [first], {first}
        while waiting:
            i, j = waiting.pop()
            for other in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if other in left:
                    left.discard(other)
                    piece.add(other)
                    waiting.append(other)
        if len(piece) >= len(largest):
            largest = piece
    return largest


def _loops(cells: Collection[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    # The corners of the cells along each border, with the piece on the left.
    onward: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for i, j in sorted(cells):
        for beside, start, end in (
            ((i, j - 1), (i, j), (i + 1, j)),
            ((i + 1, j), (i + 1, j), (i + 1, j + 1)),
            ((i, j + 1), (i + 1, j + 1), (i, j + 1)),
            ((i - 1, j), (i, j + 1), (i, j)),
        ):
            if beside not in cells:
                onward.setdefault(start, []).append(end)
    loops = []
    while onward:
        first = here = next(iter(onward))
        loop = [first]
        while here in onward:
            following = onward[here].pop()
            if not onward[here]:
                del onward[here]
            here = following
            if here == first:
                break
            loop.append(here)
        loops.append(loop)
    return loops


def _on_true_edge(walls: SheetWalls, points: numpy.ndarray, cell: float) -> numpy.ndarray:
    # The middle of each side goes out or in until both walls just end.
    following = numpy.roll(points, -1, axis=0)
    sides = following - points
    out = numpy.stack((sides[:, 1], -sides[:, 0]), axis=1) / cell
    moved = []
    for middle, way in zip((points + following) / 2, out, strict=True):
        inside, outside = -0.5 * cell, 0.5 * cell
        for _ in range(_HALVES):
            half = (inside + outside) / 2
            if walls.has(middle + half * way):
                inside = half
            else:
                outside = half
        moved.append(middle + inside * way)
    return numpy.array(moved)
