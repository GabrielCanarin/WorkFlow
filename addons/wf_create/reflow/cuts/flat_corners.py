# Where the rows run slanted to a cut, the engine ends them in quads with three vertices on it, as
# good as triangles. Those are folded into the mesh, each with the quads beside it. It also leaves
# quads that are split by a vertex no other one has.
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy

from ...services.polylines import Line, point_tree, reflected, resampled
from ...services.surface_grid import Grid
from ...services.surface_topology import unit
from ..quad_mesh import QuadMesh
from .borders import ONE_PLACE, Part

# As a cosine: a border that turns less than this at a vertex has no corner there.
_FLAT = -0.7
# How many edges a vertex has where only one quad touches the border, and where two do.
_ALONE, _REGULAR = 2, 3
# In quads: how closely the cuts are looked at.
_STEP = 0.05
# So many of them are folded at most.
_MOST = 40


@dataclass(frozen=True)
class _Flat:
    quad: int
    # The vertex in the middle of the three, the one across from it and the two beside it.
    corner: int
    inner: int
    beside: tuple[int, int]


def without_flat_corners(part: Part, lines: Sequence[Line]) -> Part:
    cuts = numpy.concatenate([resampled(line, _STEP * part.quad).points for line in lines])
    ends = [line.points[[0, -1]] for line in lines if not line.closed]
    ends = numpy.concatenate(ends) if ends else cuts[:0]
    if part.mirror is not None:
        cuts, ends = (
            numpy.concatenate((places, reflected(places, part.mirror))) for places in (cuts, ends)
        )
    for _ in range(_MOST):
        folded = _with_one_less(part, cuts, ends)
        if folded is None:
            break
        part = replace(part, mesh=folded)
    return part


def _with_one_less(part: Part, cuts: numpy.ndarray, ends: numpy.ndarray) -> QuadMesh | None:
    # And without the one across the mirror. None when there are no more.
    mesh = part.mesh
    grid = Grid.of(mesh.quads, len(mesh.points))
    flat = _flat_corners(part, grid, cuts)
    at_end = numpy.zeros(len(mesh.points), dtype=bool)
    if len(ends):
        nearest, away = point_tree(mesh.points).nearest(ends)
        at_end[nearest[away < ONE_PLACE * part.quad]] = True
    for quad, one in flat.items():
        both = [one]
        if part.mirror is not None:
            twin = _twin_of(quad, part)
            if twin not in flat:
                continue
            both += [flat[twin]] if twin != quad else []
        others, vertices = both[-1].beside, mesh.quads[[each.quad for each in both]]
        shared = [] if len(both) == 1 else numpy.intersect1d(*vertices).tolist()
        if at_end[list(one.beside)].all() or not set(shared) <= {*one.beside} & {*others}:
            continue
        for each in both:
            mesh = _folded(mesh, grid, each, at_end, inwards=bool(shared))
        gone = mesh.quads[:, 0] == mesh.quads[:, 1]
        return without_split_quads(QuadMesh(mesh.points, mesh.quads[~gone]))
    return None


def _flat_corners(part: Part, grid: Grid, cuts: numpy.ndarray) -> dict[int, _Flat]:
    # By quad.
    mesh, found, nearest_cut = part.mesh, {}, point_tree(cuts)
    alone = grid.border & (grid.valence == _ALONE)
    for quad in numpy.flatnonzero(alone[mesh.quads].sum(axis=1) == 1).tolist():
        vertices = mesh.quads[quad]
        at = int(numpy.flatnonzero(alone[vertices])[0])
        corner, after, inner, before = vertices[(at + numpy.arange(4)) % 4].tolist()
        # The way the cut goes there, which the quads may not follow yet.
        nearest, away = nearest_cut.nearest(mesh.points[[before, corner, after]])
        if grid.border[inner] or away.max() > part.quad:
            continue
        places = cuts[nearest]
        ways = unit(places[[0, 2]] - places[1])
        if ways[0] @ ways[1] < _FLAT:
            found[quad] = _Flat(quad, corner, inner, (before, after))
    return found


def _twin_of(quad: int, part: Part) -> int:
    middles = part.mesh.points[part.mesh.quads].mean(axis=1)
    away = numpy.linalg.norm(middles - reflected(middles[quad], part.mirror), axis=1)
    return int(away.argmin())


def _folded(
    mesh: QuadMesh, grid: Grid, flat: _Flat, at_end: numpy.ndarray, *, inwards: bool
) -> QuadMesh:
    # The quads keep their numbers: one that is gone has all its vertices in one place. inwards:
    # the two beside the corner stay, as where its image has one of them as well.
    points, quads = mesh.points.copy(), mesh.quads.copy()
    before, after = flat.beside
    quads[flat.quad] = flat.corner
    if inwards or grid.valence[[before, after]].min() > _REGULAR:
        points[flat.inner] = points[flat.corner]
        return QuadMesh(points, quads)
    kept, other = (after, before) if at_end[after] else (before, after)
    if not at_end[kept]:
        points[kept] = points[flat.corner]
    quads[quads == other] = kept
    return QuadMesh(points, quads)


def without_split_quads(mesh: QuadMesh) -> QuadMesh:
    # Two quads around one vertex are one.
    while True:
        grid = Grid.of(mesh.quads, len(mesh.points))
        split = numpy.flatnonzero((grid.valence == _ALONE) & ~grid.border)
        if not len(split):
            return mesh
        quads = mesh.quads.copy()
        one, last = numpy.flatnonzero((quads == split[0]).any(axis=1))
        across = quads[last, (int(numpy.flatnonzero(quads[last] == split[0])[0]) + 2) % 4]
        # Back to back they hold nothing between them.
        gone = [one, last] if across in quads[one] else [last]
        quads[one][quads[one] == split[0]] = across
        mesh = QuadMesh(mesh.points, numpy.delete(quads, gone, axis=0))
