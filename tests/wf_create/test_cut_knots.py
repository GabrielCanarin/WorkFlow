import numpy
import pytest
from quad_sheets import quad_sheet

from wf_create.reflow.cuts.knots import without_knots
from wf_create.reflow.quad_mesh import QuadMesh, edge_uses
from wf_create.services.surface_fit import folded_vertices

pytestmark = pytest.mark.blender


def knotted(loop: list[int], size: float, across: int = 1) -> QuadMesh:
    # A sheet of quads where the ones in that loop, so many side by side, are drawn together to that
    # size and get a ring of smaller ones inside them.
    points, quads = quad_sheet(5, 5)
    middle = points[loop].mean(axis=0)
    points[loop] = middle + size * (points[loop] - middle)
    count, within = len(points), dict(zip(loop, range(len(points), len(points) + 6), strict=False))
    inside = numpy.isin(quads, loop).all(axis=1)
    assert inside.sum() == across
    ring = [
        (one, two, within[two], within[one])
        for one, two in zip(loop, [*loop[1:], loop[0]], strict=True)
    ]
    core = numpy.vectorize(within.get)(quads[inside])
    points = numpy.concatenate((points, middle + 0.5 * (points[loop] - middle)))
    assert len(points) == count + len(loop)
    return QuadMesh(points, numpy.concatenate((quads[~inside], ring, core)))


SQUARE = [14, 20, 21, 15]
OBLONG = [14, 20, 26, 27, 21, 15]


@pytest.mark.parametrize(("loop", "across"), [(SQUARE, 1), (OBLONG, 2)])
def test_without_knots_closes_the_ring_with_as_few_quads_as_fit(loop, across):
    made = without_knots(knotted(loop, 0.1, across))

    assert len(made.quads) == 25
    assert len(made.points) == 36
    assert edge_uses(made.quads)[1].max() == 2
    assert not folded_vertices(made.points, made.quads).any()


def test_without_knots_takes_what_is_caught_between_the_tiny_quads():
    # One of the ring inside the knot is as wide as a quad of the sheet.
    mesh = knotted(SQUARE, 0.1)
    first, second, third, fourth = SQUARE
    points = mesh.points.copy()
    points[[first, second, third, fourth], 0] = 2.1, 3, 2.6, 2.5
    points[[first, second, third, fourth], 1] = 2.5, 2.5, 2.6, 2.6
    points[-4:] = [(2.54, 2.55, 0), (2.56, 2.55, 0), (2.56, 2.57, 0), (2.54, 2.57, 0)]

    assert len(without_knots(QuadMesh(points, mesh.quads)).quads) == 25


def test_without_knots_leaves_small_quads_that_are_no_knot():
    mesh = knotted(SQUARE, 0.9)

    assert without_knots(mesh) is mesh
