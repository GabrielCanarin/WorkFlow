# What may not be wrong with a finished mesh of quads.
from dataclasses import astuple, dataclass
from typing import Self

import numpy

from ..services.surface_fit import folded_vertices
from .crossing import crossing_quads
from .quad_mesh import QuadMesh, edge_uses
from .rows.mouths import openings


@dataclass(frozen=True)
class Faults:
    # Edges with a single quad where the shape has no border, and edges with more than two.
    open: int
    shared: int
    folds: int
    crossings: int
    # Quads said to be of a tube of its own though they share a vertex with the body.
    false_marks: int

    def any(self) -> bool:
        return any(astuple(self))

    def no_worse_than(self, other: Self) -> bool:
        return all(new <= old for new, old in zip(astuple(self), astuple(other), strict=True))


def faults(
    mesh: QuadMesh, rims: numpy.ndarray | None = None, tubes: numpy.ndarray | None = None
) -> Faults:
    # `rims`: places on the borders of the shape. `tubes`: for each quad the number of the tube it
    # belongs to, or 0. A tube may go through the body and through other tubes, not through itself.
    uses = edge_uses(mesh.quads)[1]
    tubes = numpy.zeros(len(mesh.quads), dtype=numpy.int64) if tubes is None else tubes
    false_marks = _touching_the_body(mesh, tubes)
    if false_marks:
        tubes = numpy.zeros_like(tubes)
    is_open = int((uses == 1).sum())
    if rims is not None and len(rims):
        is_open = sum(map(len, openings(mesh, rims, _typical_side(mesh))))
    crossings = sum(tubes[one] == tubes[other] for one, other in crossing_quads(mesh))
    folds = int(folded_vertices(mesh.points, mesh.quads).sum())
    return Faults(is_open, int((uses > 2).sum()), folds, int(crossings), false_marks)


def _touching_the_body(mesh: QuadMesh, tubes: numpy.ndarray) -> int:
    in_body = numpy.zeros(len(mesh.points), dtype=bool)
    in_body[mesh.quads[tubes == 0]] = True
    return int(in_body[mesh.quads[tubes > 0]].any(axis=1).sum())


def _typical_side(mesh: QuadMesh) -> float:
    ways = mesh.points[mesh.quads[:, 0]] - mesh.points[mesh.quads[:, 1]]
    return float(numpy.median(numpy.linalg.norm(ways, axis=1)))
