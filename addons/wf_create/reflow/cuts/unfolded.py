# The engine makes half a part, and may put the corner of that half a few vertices up the mirror
# instead of where the cut meets it. The end of the border then lies folded on its own reflection,
# along the mirror. Here it opens again and goes back to the cut.
import numpy

from ...core.mirror import Plane
from ...services.surface_grid import Grid
from ..quad_mesh import QuadMesh, median_edge

# The corner of the half and its reflection are two quads around one vertex.
_CORNER = 2
# In quads, how far from the mirror the fold may lie, and in vertices, how long it may be.
_BESIDE, _LONGEST = 0.3, 8


def unfolded(mesh: QuadMesh, mirror: Plane) -> QuadMesh:
    grid = Grid.of(mesh.quads, len(mesh.points))
    away = numpy.abs(mesh.points[:, mirror.axis] - mirror.place)
    beside = away < _BESIDE * median_edge(mesh)
    for corner in numpy.flatnonzero((grid.valence == _CORNER) & ~grid.border & beside).tolist():
        grid = Grid.of(mesh.quads, len(mesh.points))
        fold = _fold_from(grid, corner)
        if fold is not None and beside[fold].all():
            mesh = _opened(mesh, grid, fold, mirror)
    return mesh


def _fold_from(grid: Grid, corner: int) -> list[int] | None:
    # From the corner straight to the border, the shorter way. None when that is far.
    found = []
    for first in numpy.flatnonzero(grid.start == corner).tolist():
        way, side = [corner], first
        while side >= 0 and len(way) <= _LONGEST and not grid.border[way[-1]]:
            way.append(int(grid.end[side]))
            side = int(grid.straight_on[side])
        if grid.border[way[-1]]:
            found.append(way)
    return min(found, key=len, default=None)


def _opened(mesh: QuadMesh, grid: Grid, fold: list[int], mirror: Plane) -> QuadMesh:
    # The vertices of the fold stay on the lower side of the mirror and get twins on the upper one.
    points, quads = mesh.points.copy(), mesh.quads.copy()
    middle = points[fold[-1]].copy()
    middle[mirror.axis] = mirror.place
    # The fold itself may lie a little to one side.
    beside = numpy.where(numpy.isin(quads, fold), 0, points[quads, mirror.axis] - mirror.place)
    upper = beside.sum(axis=1) > 0
    lower_end, upper_end = _beside_on_the_border(mesh, grid, fold[-1], mirror)
    folded = fold[1:]
    share = numpy.arange(1, len(fold))[:, None] / len(fold)
    for twin, vertex in enumerate(folded, len(points)):
        quads[upper] = numpy.where(quads[upper] == vertex, twin, quads[upper])
    twins = middle + share * (points[upper_end] - middle)
    points[folded] = middle + share * (points[lower_end] - middle)
    points[fold[0]] = middle
    return QuadMesh(numpy.concatenate((points, twins)), quads)


def _beside_on_the_border(
    mesh: QuadMesh, grid: Grid, vertex: int, mirror: Plane
) -> tuple[int, int]:
    edges = grid.pairs[(grid.uses == 1) & (grid.pairs == vertex).any(axis=1)]
    others = edges[edges != vertex]
    lower, *_, upper = others[numpy.argsort(mesh.points[others, mirror.axis])].tolist()
    return lower, upper
