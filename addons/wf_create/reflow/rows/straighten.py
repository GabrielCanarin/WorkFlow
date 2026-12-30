# The mesh of the engine, with its rows laid again: the steps, their order, and which of them stand.
from collections.abc import Sequence

import numpy

from ...services.surface_topology import triangle_tree
from ..faults import Faults, faults
from ..quad_mesh import QuadMesh, edges_of, median_edge
from ..shape import Shape
from .close import borders_of, closed
from .come_out import come_out
from .finish import eased, finished
from .kept_surface import KeptSurface
from .knots import without_knots
from .lines import with_lines
from .made_mesh import without_loose
from .refill import refilled
from .relaid import sheets_laid
from .settled import settled
from .strips import rejoined

# A second look round the irregular vertices wins something on about one mesh in eight: where one
# edit that failed by a hair left a spiral that ten others wait for. It costs as much time as the
# first, so only a small mesh gets it. Where more vertices than this are irregular, that one spiral
# is a smaller part of them than the look has to win.
_SMALL_MESH, _FEW_IRREGULAR = 8000, 250
_WORTH_IT = 0.96
# What an open edge or one of three quads counts against a fold or a crossing. Where every step has
# some, as in loose sheets, one more or less does not outweigh hundreds of folds.
_OPEN_WEIGHS, _OPEN_EVERYWHERE_WEIGHS = 10_000, 10


def straightened(shape: Shape, engine_mesh: QuadMesh) -> QuadMesh:
    # The mesh after the last step that leaves nothing wrong.
    steps = _Steps(shape, without_loose(engine_mesh))
    steps.go_on(closed(shape, steps.last))
    # Good rows look bad where the engine left the vertices.
    steps.go_on(eased(shape, steps.last))
    woven, outside = without_knots(shape, steps.last)
    steps.go_on(woven)
    if steps.go_on(refilled(shape, steps.last)):
        _second_look(shape, steps)
    steps.go_on(rejoined(shape, steps.last))
    steps.go_on(with_lines(shape, steps.last))
    _finish(shape, outside, steps)
    return least_wrong(steps.stood[::-1], borders_of(shape))


class _Steps:
    def __init__(self, shape: Shape, mesh: QuadMesh) -> None:
        self.surface = KeptSurface(shape.points)
        self.last = mesh
        self.stood: list[QuadMesh] = []

    def go_on(self, after: QuadMesh) -> bool:
        # A step that cuts a part of the shape away does not stand.
        kept = self.surface.kept(self.last, after)
        if kept is not None:
            self.last = kept
        self.stood.append(self.last)
        return kept is not None


def _second_look(shape: Shape, steps: _Steps) -> None:
    first = steps.last
    irregular = _irregular(first)
    if len(first.quads) >= _SMALL_MESH or irregular > _FEW_IRREGULAR:
        return
    second = refilled(shape, first)
    if _irregular(second) <= _WORTH_IT * irregular and not steps.surface.loses(first, second):
        steps.last = steps.stood[-1] = second


def _finish(shape: Shape, outside: Shape, steps: _Steps) -> None:
    quad = median_edge(steps.last)
    laid, sheets = sheets_laid(shape, steps.last, triangle_tree(shape.points, shape.triangles))
    mesh = finished(outside, laid)
    if sheets:
        mesh = settled(shape, mesh, sheets, quad)
    if steps.go_on(mesh):
        tree = triangle_tree(outside.points, outside.triangles)
        steps.stood.append(come_out(outside, laid, steps.last, tree))


def _irregular(mesh: QuadMesh) -> int:
    return int((~numpy.isin(numpy.bincount(edges_of(mesh.quads).ravel()), (0, 4))).sum())


def least_wrong(meshes: Sequence[QuadMesh], rims: numpy.ndarray) -> QuadMesh:
    # The first with nothing wrong. When there is none, the one with the least.
    found: list[Faults] = []
    for mesh in meshes:
        found.append(faults(mesh, rims))
        if not _holes(found[-1]) and not _others(found[-1]):
            return mesh
    everywhere = min(map(_holes, found)) > 0
    weight = _OPEN_EVERYWHERE_WEIGHS if everywhere else _OPEN_WEIGHS
    wrong = [weight * _holes(one) + _others(one) for one in found]
    return meshes[wrong.index(min(wrong))]


def _holes(found: Faults) -> int:
    return found.open + found.shared


def _others(found: Faults) -> int:
    return found.folds + found.crossings + found.false_marks
