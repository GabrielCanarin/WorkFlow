import numpy
import pytest
from quad_sheets import quad_sheet
from reflow_shapes import straight

from wf_create.core.mirror import Plane
from wf_create.reflow.cuts.beside import beside, other_side, stays_alike
from wf_create.reflow.cuts.borders import Part, border_along
from wf_create.reflow.quad_mesh import QuadMesh, edge_uses
from wf_create.services.polylines import reflected

pytestmark = pytest.mark.blender

MIDDLE = Plane(0, 0.0)
LOW, LEFT, RIGHT = (
    straight((-6, 0, 0), (6, 0, 0)),
    straight((-6, 0, 0), (-6, 8, 0)),
    straight((6, 0, 0), (6, 8, 0)),
)


def sheet(across: int = 12) -> Part:
    points, quads = quad_sheet(across, 8)
    return Part(QuadMesh(points * (12 / across, 1, 1) - (6, 0, 0), quads), 1.0, MIDDLE)


def uneven() -> Part:
    # Its rows are closer to one end on one side of the mirror, and to the other on the other side.
    part = sheet()
    points = part.mesh.points.copy()
    points[:, 1] += points[:, 0] / 6 * 1.2 * numpy.sin(points[:, 1] / 8 * numpy.pi)
    return Part(QuadMesh(points, part.mesh.quads), 1.0, MIDDLE)


def count(part: Part, line) -> int:
    return len(border_along(part.mesh, line))


def test_stays_alike_only_where_both_sides_are():
    assert stays_alike(sheet(), RIGHT)
    assert not stays_alike(uneven(), RIGHT)


@pytest.mark.parametrize(("across", "expected"), [(12, True), (13, False)])
def test_what_has_no_vertex_on_the_mirror_does_not_stay_alike(across, expected):
    assert stays_alike(sheet(across), LOW) == expected


@pytest.mark.parametrize("make", [sheet, uneven])
def test_beside_gives_both_sides_of_the_mirror_as_many(make):
    places = numpy.linspace((6, 0, 0), (6, 8, 0), 13)

    made = beside(make(), RIGHT, [RIGHT], places)

    assert made.mirror == MIDDLE
    assert (count(made, RIGHT), count(made, LEFT)) == (13, 13)
    assert (edge_uses(made.mesh.quads)[1] <= 2).all()


def test_beside_gives_one_more_where_the_mirror_is_in_the_middle_of_a_quad():
    made = beside(sheet(13), LOW, [LOW], numpy.linspace((-6, 0, 0), (6, 0, 0), 15))

    assert count(made, LOW) == 15


def test_other_side_goes_by_the_order_where_another_vertex_is_nearer():
    part = uneven()
    border = border_along(part.mesh, RIGHT)

    found = other_side(part, RIGHT, border)

    assert sorted(found) == sorted(border_along(part.mesh, LEFT))
    heights = part.mesh.points[border][:, 1], part.mesh.points[found][:, 1]
    assert (numpy.argsort(heights[0]) == numpy.argsort(heights[1])).all()
    nearest = numpy.linalg.norm(
        part.mesh.points[:, None] - reflected(part.mesh.points[border], MIDDLE), axis=2
    ).argmin(axis=0)
    assert len(set(nearest.tolist())) < len(border)
