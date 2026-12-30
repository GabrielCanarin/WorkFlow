# The ring of one drawn circle. It could take the place of many patches of quads: each is tried,
# evened with the rows round it, and the one that leaves the squarest quads is kept.
import itertools
from collections.abc import Iterator
from dataclasses import dataclass

import numpy

from ...services.polylines import Line, point_tree
from ...services.surface_loops import SHARPEST, SLACK, Inset, Search, insets, sharpest_corner
from ..quad_mesh import QuadMesh
from .ground import Ground, Relaid
from .squared import firm_vertices, rows_from, squared, squares_of
from .wrong import Wrong

# In quads, beside the radius of the circle: how far round it the quads are looked at.
_ROUND = 9
# In quads: how far from the circle the middle of a patch may lie, along two ways across.
_ASIDE = (-0.5, 0.0, 0.5)
_MOST = 40
# How freely the vertices move by the rows from the ring on, and in how many rounds.
_FREE, _ROUNDS = numpy.array([1, 1, 1, 1, 0.8, 0.5, 0.25, 0]), 120
# How many rows from the ring on count, and what is minded there: how far the quads are from
# squares, once more for the worst one, and how unlike the others they are in size.
_ROWS, _WORST, _SIZE = 3, 0.15, 0.2


@dataclass(frozen=True)
class _Part:
    # The quads near the circle as a mesh of their own, with where they are in the whole one.
    mesh: QuadMesh
    points: numpy.ndarray
    quads: numpy.ndarray


@dataclass(frozen=True)
class _Tried:
    inset: Inset
    # Where its vertices went in the end, and how much there is to mind.
    mesh: QuadMesh
    minded: float


def ring_on(mesh: QuadMesh, circle: Line, ground: Ground) -> Relaid | None:
    # None where the circle has no room for a ring.
    part = _part_round(mesh, circle, ground.quad)
    was, firm = Wrong.of(part.mesh, ground), firm_vertices(part.mesh, ground)
    aside = ground.quad * numpy.array(list(itertools.product(_ASIDE, _ASIDE)))
    for slack in SLACK:
        tried = _tried(part.mesh, circle, ground, Search(aside, firm, slack))
        for each in sorted(tried, key=lambda each: each.minded):
            if Wrong.of(each.mesh, ground).no_worse_than(was):
                return _put_back(mesh, part, each)
    return None


def _part_round(mesh: QuadMesh, circle: Line, quad: float) -> _Part:
    middle = circle.points[:-1].mean(axis=0)
    reach = numpy.linalg.norm(circle.points - middle, axis=1).max() + _ROUND * quad
    away = numpy.linalg.norm(mesh.points[mesh.quads].mean(axis=1) - middle, axis=1)
    near = numpy.flatnonzero(away < reach)
    used, quads = numpy.unique(mesh.quads[near], return_inverse=True)
    return _Part(QuadMesh(mesh.points[used], quads.reshape(-1, 4)), used, near)


def _tried(mesh: QuadMesh, circle: Line, ground: Ground, search: Search) -> Iterator[_Tried]:
    size = numpy.median(squares_of(mesh.points[mesh.quads]).size)
    found = insets(mesh.points, mesh.quads, circle, ground.walls, search)
    for inset in itertools.islice(found, _MOST):
        plain = QuadMesh(inset.points, inset.quads)
        rows = rows_from(plain, inset.ring, len(_FREE) - 1)
        near = inset.quads[rows[inset.quads].min(axis=1) <= _ROWS]
        # On a limb hardly wider than the circle the evening may fold what the inset does not.
        for points in (_evened(plain, inset, rows, search.firm, ground), inset.points):
            if sharpest_corner(points, inset.quads, mesh.points) > SHARPEST:
                yield _Tried(inset, QuadMesh(points, inset.quads), _minded(points[near], size))


def _evened(
    mesh: QuadMesh, inset: Inset, rows: numpy.ndarray, firm: numpy.ndarray, ground: Ground
) -> numpy.ndarray:
    free, line = _FREE[rows], point_tree(inset.line)
    free[firm] = 0

    def on_line(points: numpy.ndarray) -> None:
        points[inset.ring] = inset.line[line.nearest(points[inset.ring])[0]]

    return squared(mesh, free, ground, _ROUNDS, on_line)


def _minded(quads: numpy.ndarray, size: float) -> float:
    squares = squares_of(quads)
    unlike = (numpy.log(squares.size / size) ** 2).mean()
    return float(squares.off.mean() + _WORST * squares.off.max() + _SIZE * unlike)


def _put_back(mesh: QuadMesh, part: _Part, best: _Tried) -> Relaid:
    points, known, count = best.mesh.points, len(part.points), len(mesh.points)
    places = numpy.concatenate((mesh.points, points[known:]))
    places[part.points] = points[:known]
    names = numpy.concatenate((part.points, count + numpy.arange(len(points) - known)))
    replaced = part.quads[best.inset.replaced]
    new = names[best.mesh.quads[len(part.quads) - len(replaced) :]]
    quads = numpy.concatenate((numpy.delete(mesh.quads, replaced, axis=0), new))
    return Relaid(QuadMesh(places, quads), replaced)
