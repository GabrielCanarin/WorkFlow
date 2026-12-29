# The neck of a bottle as a sleeve, and rows on it.
from functools import cache

import numpy
from reflow_tubes import COLUMNS, bottle, shape_of

from wf_create.reflow.limbs.closed_rows import ClosedRow
from wf_create.reflow.limbs.faces import Faces
from wf_create.reflow.limbs.find import limbs_of
from wf_create.reflow.limbs.sleeve import Sleeve, sleeve_of
from wf_create.reflow.limbs.terrain import Terrain
from wf_create.reflow.quad_mesh import QuadMesh


@cache
def neck(size: float = 1.0, longer: float = 1.0) -> Sleeve:
    # longer: how many times as long as wide each quad is.
    mesh = bottle()
    mesh = QuadMesh(mesh.points * (size, size, size * longer), mesh.quads)
    limb = limbs_of(Terrain.of_quads(mesh), size)[0]
    return sleeve_of(shape_of(mesh, quad=size), mesh, Faces(mesh.quads), limb)


def level_row(sleeve: Sleeve, height: float) -> list[int]:
    # The vertices of the row at a height in the order they follow each other.
    points = sleeve.chart.points
    level = numpy.flatnonzero(numpy.abs(points[:, 2] - height) < 1e-6)
    assert len(level) == COLUMNS
    x, y, _ = points[level].T
    return level[numpy.argsort(numpy.arctan2(y, x))].tolist()


def closed_row(sleeve: Sleeve, height: float, worth: float = 0) -> ClosedRow:
    return ClosedRow(sleeve, level_row(sleeve, height), worth)
