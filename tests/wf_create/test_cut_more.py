import numpy
import pytest
from quad_sheets import quad_sheet
from reflow_shapes import straight

from wf_create.reflow.cuts.borders import Part, border_along
from wf_create.reflow.cuts.more import with_more, with_one_more
from wf_create.reflow.quad_mesh import QuadMesh, edge_uses
from wf_create.services.surface_gaps import border_loops

pytestmark = pytest.mark.blender

ACROSS = 12


def sheet(along: int) -> tuple[Part, list]:
    # And the cuts on two sides of it that are across from each other.
    part = Part(QuadMesh(*quad_sheet(ACROSS, along)), 1.0)
    return part, [straight((0, at, 0), (ACROSS, at, 0)) for at in (0, along)]


def assert_sound(mesh: QuadMesh) -> None:
    assert (edge_uses(mesh.quads)[1] <= 2).all()
    assert len(border_loops(mesh.quads)) == 1


def test_with_one_more_runs_a_row_to_the_border_that_is_no_cut():
    part, (low, high) = sheet(8)

    made = with_one_more(part, low, [low, high]).mesh

    assert len(border_along(made, low)) == ACROSS + 2
    assert len(border_along(made, high)) == ACROSS + 1
    assert_sound(made)


def test_with_one_more_leaves_the_shape_of_the_border():
    part, (low, high) = sheet(8)

    made = with_one_more(part, low, [low]).mesh

    places = made.points[border_along(made, high)]
    assert len(places) == ACROSS + 2
    assert places[:, 1] == pytest.approx(8)
    assert (numpy.diff(places[:, 0]) > 0.2).all() or (numpy.diff(places[:, 0]) < -0.2).all()


def test_with_one_more_makes_none_where_every_border_is_a_cut():
    part, (low, high) = sheet(8)
    sides = [straight((at, 0, 0), (at, 8, 0)) for at in (0, ACROSS)]

    assert with_one_more(part, low, [low, high, *sides]) is None


def test_with_more_gives_a_narrow_strip_rows_from_side_to_side():
    part, (low, _) = sheet(1)

    made = with_more(part, low, [low], ACROSS + 6).mesh

    assert len(border_along(made, low)) == ACROSS + 6
    assert_sound(made)


def test_with_more_leaves_what_has_room_for_columns():
    part, (low, _) = sheet(8)

    assert with_more(part, low, [low], ACROSS + 6) is part
