# Lays the thin sheets of a mesh again, such as cloth: rows parallel to the hem, columns that fall
# with the sheet, thin rows beside the free borders, corners of quads on the real corners.
from collections.abc import Iterator
from dataclasses import dataclass, replace

import numpy

from ...services.polylines import length_of
from ...services.surface_topology import Walls as Triangles
from ...services.surface_topology import quad_vertex_normals
from ..quad_mesh import QuadMesh, edge_uses, median_edge
from ..shape import Shape
from ..vectors import soft_unit
from .made_mesh import without_loose
from .mended import mended
from .rims import Rim, rims_of
from .sheet_grid import NEAR_HEM, THIN, SheetGrid, Taper, hem_of, hem_places
from .sheet_outline import Edge, SheetPlane, SheetWalls, edge_of, own_triangles
from .sheets import Sheets, Thickness, sheets_of
from .walls import Walls

# The least quads of a sheet that is laid again, and in quads how near two of them are the same.
_FEWEST, _SAME = 100, 4
# The part of a sheet that hangs from a row at least.
_LEAST_PART = 0.45
# What a row costs for each quad of the sheet above it, and what it wins for each irregular vertex
# below, in edges.
_LEFT_OUT, _IRREGULAR = 0.03, 3
# The part of the normals of a sheet that goes one way: less, and it is not flat enough.
_FLAT = 0.75
# The least columns.
_NARROWEST = 6
_FEWEST_ROWS = 4
# In quads: the least height of a row.
_LOWEST = 0.9
# So many rows are tried when the first ones lay walls through each other, and so many more
# crossings than before are borne.
_TRIES, _MORE_CROSSINGS = 5, 3


@dataclass(frozen=True)
class LaidSheet:
    # The vertices of both walls, by row from where the sheet hangs and by column.
    front: numpy.ndarray
    back: numpy.ndarray
    edge: Edge
    grid: SheetGrid


@dataclass(frozen=True)
class _Relaid:
    mesh: QuadMesh
    sheet: LaidSheet
    # For each vertex before whether it is still there.
    used: numpy.ndarray


def sheets_laid(shape: Shape, mesh: QuadMesh, tree: Triangles) -> tuple[QuadMesh, list[LaidSheet]]:
    # `tree`: the triangles of the shape.
    quad = median_edge(mesh)
    thickness = Thickness(tree, quad)
    seen: list[numpy.ndarray] = []
    laid: list[LaidSheet] = []
    while True:
        sheets = sheets_of(mesh, thickness)
        for sheet in _new_ones(sheets, seen, quad):
            relaid = _best(shape, mesh, sheets, sheet, quad)
            if relaid:
                break
        else:
            return mesh, laid
        names = numpy.cumsum(relaid.used) - 1
        laid = [replace(one, front=names[one.front], back=names[one.back]) for one in laid]
        laid.append(relaid.sheet)
        mesh = relaid.mesh


def _new_ones(sheets: Sheets, seen: list[numpy.ndarray], quad: float) -> Iterator[list[int]]:
    # The large ones that were not tried yet, the largest first.
    for sheet in sorted(sheets.found, key=len, reverse=True):
        middle = sheets.middles[sheet].mean(axis=0)
        if len(sheet) < _FEWEST:
            return
        if any(numpy.linalg.norm(middle - other) < _SAME * quad for other in seen):
            continue
        seen.append(middle)
        yield sheet


def _best(
    shape: Shape, mesh: QuadMesh, sheets: Sheets, sheet: list[int], quad: float
) -> _Relaid | None:
    # A row that is not level round the sheet lays walls through each other. Then the next one is
    # taken.
    borne = _crossings(mesh) + _MORE_CROSSINGS
    best, fewest = None, borne + 1
    rows = [
        rim for rim in rims_of(mesh, sheets, sheet) if len(rim.inside) >= _LEAST_PART * len(sheet)
    ]
    for _ in range(_TRIES):
        if not rows:
            break
        rim = min(rows, key=lambda one: _cost(mesh, sheets, sheet, one))
        rows = [one for one in rows if len(one.way) != len(rim.way)]
        relaid = _hung_from(shape, mesh, sheets, rim, quad)
        if relaid is None or not _closed(relaid.mesh):
            continue
        after = mended(relaid.mesh, shape.walls, quad, enough=borne)
        crossings = _crossings(after)
        if crossings < fewest:
            best, fewest = replace(relaid, mesh=after), crossings
        if crossings <= borne:
            break
    return best


def _cost(mesh: QuadMesh, sheets: Sheets, sheet: list[int], rim: Rim) -> float:
    below = set(mesh.quads[rim.inside].ravel().tolist()) - set(rim.way)
    irregular = sum(int(sheets.grid.valence[vertex] != 4) for vertex in below)
    return rim.cost + _LEFT_OUT * (len(sheet) - len(rim.inside)) - _IRREGULAR * irregular


def _crossings(mesh: QuadMesh) -> int:
    return len(Walls(mesh.quads).crossings(mesh.points))


def _closed(mesh: QuadMesh) -> bool:
    # Every edge has two quads that run along it in opposite directions.
    quads = mesh.quads
    sides = numpy.stack((quads, numpy.roll(quads, -1, axis=1)), axis=2).reshape(-1, 2)
    if not (edge_uses(quads)[1] == 2).all():
        return False
    return len(numpy.unique(sides @ [len(mesh.points), 1])) == len(sides)


def _hung_from(
    shape: Shape, mesh: QuadMesh, sheets: Sheets, rim: Rim, quad: float
) -> _Relaid | None:
    plane = _plane_of(mesh, sheets, rim)
    columns = (len(rim.way) - 2) // 2
    if plane is None or len(rim.way) % 2 or columns < _NARROWEST:
        return None
    points = mesh.points
    own = own_triangles(shape, mesh, sheets, rim.inside, quad)
    walls = SheetWalls(plane, shape.points, own)
    edge = edge_of(walls, points[numpy.unique(mesh.quads[rim.inside])], quad)
    if edge is None:
        return None
    front, back = _two_sides(mesh, rim, plane, columns)
    ends = plane.flat((points[front[[0, -1]]] + points[back[[0, -1]]]) / 2)
    hem = hem_of(edge.points, ends, quad)
    if hem is None:
        return None
    bottom = hem_places(hem, columns)
    if bottom is None:
        return None
    width = numpy.median(numpy.linalg.norm(numpy.diff(points[front], axis=0), axis=1))
    height = 0.5 * (length_of(hem.left) + length_of(hem.right))
    taper = Taper(1.0, THIN, NEAR_HEM)
    count = max(_FEWEST_ROWS, round(taper.wanted(height, max(width, _LOWEST * quad))))
    grid = SheetGrid(hem, bottom, taper.spread(1.0, count))
    return _replaced(mesh, rim, (front, back), edge, grid)


def _plane_of(mesh: QuadMesh, sheets: Sheets, rim: Rim) -> SheetPlane | None:
    # None when the sheet is not flat enough. Its front looks away from the middle of the mesh.
    points, normals = mesh.points, sheets.normals[rim.inside]
    values, vectors = numpy.linalg.eigh((normals[:, :, None] * normals[:, None]).sum(axis=0))
    if values[-1] / values.sum() < _FLAT:
        return None
    middle = points[rim.way].mean(axis=0)
    normal = vectors[:, -1]
    if (middle - points.mean(axis=0)) @ normal < 0:
        normal = -normal
    down = points[numpy.unique(mesh.quads[rim.inside])].mean(axis=0) - middle
    down = soft_unit(down - (down @ normal) * normal)
    far = 4 * numpy.ptp(points, axis=0).max()
    return SheetPlane(middle, numpy.cross(down, normal), down, normal, far)


def _two_sides(
    mesh: QuadMesh, rim: Rim, plane: SheetPlane, columns: int
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The row as two rows that run the same way, one on each wall. An edge at each end joins them.
    way = numpy.array(rim.way)
    facing = quad_vertex_normals(mesh.points, mesh.quads)[way] @ plane.normal
    best, begin = -numpy.inf, 0
    for i in range(len(way)):
        turned = numpy.roll(facing, -i)
        apart = turned[: columns + 1].sum() - turned[columns + 1 :].sum()
        if apart > best:
            best, begin = apart, i
    way = numpy.roll(way, -begin)
    return way[: columns + 1], way[columns + 1 :][::-1]


def _replaced(
    mesh: QuadMesh,
    rim: Rim,
    sides: tuple[numpy.ndarray, numpy.ndarray],
    edge: Edge,
    grid: SheetGrid,
) -> _Relaid:
    # What hangs from the row goes, and both walls are laid between the lines of the grid.
    points, count = [mesh.points], len(mesh.points)
    walls = []
    for top, side in zip(sides, (1, -1), strict=True):
        flat = grid.under(edge.walls.plane.flat(mesh.points[top]))
        rows, columns = len(flat), len(top)
        points.append(numpy.array([edge.lifted(place, side) for place in flat[1:].reshape(-1, 2)]))
        added = numpy.arange(count, count + (rows - 1) * columns).reshape(-1, columns)
        walls.append(numpy.concatenate((top[None], added)))
        count += added.size
    quads = _quads_between(*walls)
    left = numpy.delete(mesh.quads, rim.inside, axis=0)
    ends = quads[0, [3, 0]]
    if ((left == ends[0]) & (numpy.roll(left, -1, axis=1) == ends[1])).any():
        quads = quads[:, ::-1]
    whole = QuadMesh(numpy.concatenate(points), numpy.concatenate((left, quads)))
    used = numpy.zeros(count, dtype=bool)
    used[whole.quads] = True
    names = numpy.cumsum(used) - 1
    front, back = (names[wall] for wall in walls)
    return _Relaid(without_loose(whole), LaidSheet(front, back, edge, grid), used)


def _quads_between(front: numpy.ndarray, back: numpy.ndarray) -> numpy.ndarray:
    # Row by row both walls and the narrow quads that join them on both sides, then the hem.
    quads: list[tuple[int, ...]] = []
    first, second = front.tolist(), back.tolist()
    for row in range(1, len(first)):
        above, below, behind, lower = first[row - 1], first[row], second[row - 1], second[row]
        for i in range(len(above) - 1):
            quads.append((above[i], below[i], below[i + 1], above[i + 1]))
            quads.append((behind[i], behind[i + 1], lower[i + 1], lower[i]))
        quads.append((behind[0], lower[0], below[0], above[0]))
        quads.append((above[-1], below[-1], lower[-1], behind[-1]))
    hem, under = first[-1], second[-1]
    quads += [(hem[i], under[i], under[i + 1], hem[i + 1]) for i in range(len(hem) - 1)]
    return numpy.array(quads)
