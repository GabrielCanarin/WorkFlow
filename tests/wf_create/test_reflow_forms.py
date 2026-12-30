import numpy
import pytest
from quad_doubles import needs_engine
from reflow_shapes import QUAD, SIDE, boss, knob, raised
from surface_shapes import ring

from wf_create.reflow.guides.form import Kind, frame, laid
from wf_create.reflow.guides.forms import forms
from wf_create.services.surface_topology import triangle_tree

pytestmark = [pytest.mark.blender, needs_engine]


def moved_aside(points, triangles, along):
    # The sheet and its reflection beside it.
    aside = points + numpy.array([along, 0, 0])
    twin = aside * [-1, 1, 1]
    return numpy.concatenate((aside, twin)), numpy.concatenate(
        (triangles, triangles[:, ::-1] + len(points))
    )


@pytest.mark.parametrize(("profile", "kind"), [(boss, Kind.SOFT), (knob, Kind.BUSY)])
def test_forms_find_the_one_place_that_stands_out(profile, kind):
    (form,) = forms(*raised(profile), QUAD, None)

    assert form.kind is kind
    assert form.middle[:2] == pytest.approx([SIDE / 2, SIDE / 2], abs=2 * QUAD)
    assert form.facing[2] == pytest.approx(1, abs=0.1)
    away = numpy.linalg.norm(form.ring[:, :2] - SIDE / 2, axis=1) / QUAD
    assert 2 < away.min() < away.max() < 8
    assert not form.in_middle


def test_forms_find_nothing_on_a_flat_sheet():
    assert forms(*raised(numpy.zeros_like), QUAD, None) == []


def test_forms_find_nothing_on_a_plain_round_shape():
    round_one = ring()

    assert forms(round_one.points, round_one.triangles, 0.12, None) == []


def test_forms_leave_out_a_form_with_no_room_for_a_ring():
    assert forms(*raised(boss), 6 * QUAD, None) == []


def test_forms_of_two_alike_sides_are_looked_for_on_one():
    both = moved_aside(*raised(boss), 10)

    (form,) = forms(*both, QUAD, 0.0)

    assert form.middle[0] == pytest.approx(SIDE / 2 + 10, abs=2 * QUAD)


def test_forms_on_the_plane_between_the_sides_lie_right_on_it():
    beside_the_top = SIDE / 2 - QUAD

    (form,) = forms(*raised(boss), QUAD, beside_the_top)

    assert form.in_middle
    assert form.middle[0] == beside_the_top
    assert form.facing[0] == pytest.approx(0, abs=0.05)


@pytest.mark.parametrize("facing", [(1, 0, 0), (0, 0, 1), (0.6, 0.0, 0.8)])
def test_frame_is_square_to_the_way_the_form_faces(facing):
    first, second = frame(numpy.array(facing, dtype=float))

    assert numpy.stack((first, second, facing)) @ numpy.stack((first, second, facing)).T == (
        pytest.approx(numpy.eye(3))
    )


def test_laid_puts_places_of_the_plane_on_the_surface():
    walls = triangle_tree(*raised(boss))

    top = laid(walls, numpy.array([60.0, 60, 0]), numpy.array([0, 0, 1.0]), [(0, 0), (3, 0)], QUAD)

    assert top[:, 2] == pytest.approx([2 * QUAD, 2 * QUAD], rel=0.01)
