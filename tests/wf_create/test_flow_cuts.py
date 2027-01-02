import bpy
import numpy
import pytest
from mathutils import Matrix

from wf_create.services.cut_sides import Cut
from wf_create.services.flow_cuts import add_cuts, cuts_in_engine
from wf_create.services.flow_lines import Reach, add_line, mirrors_on, read_lines
from wf_create.services.polylines import Line

pytestmark = [pytest.mark.blender, pytest.mark.usefixtures("clean_scene", "registered")]

RIGHT, LEFT = numpy.array((0.4, 0.1, 0)), numpy.array((-0.4, 0.1, 0))


@pytest.fixture
def sheet() -> bpy.types.Object:
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=20, y_subdivisions=20, size=2)
    bpy.context.object.wf_create_retopology.mirror = (True, False, False)
    return bpy.context.object


def across(start: tuple, end: tuple) -> Line:
    return Line(numpy.linspace(start, end, 21))


OVER = across((-0.8, 0.1, 0), (0.8, 0.3, 0))
BESIDE = across((0.5, -1, 0), (0.5, 1, 0))


def engine_cuts(sheet: bpy.types.Object) -> list[Cut]:
    return cuts_in_engine(sheet, Matrix(), mirrors_on(sheet))


@pytest.mark.parametrize(("start", "height"), [(RIGHT, 0.3), (LEFT, 0.1)])
def test_add_cuts_over_the_mirror_repeats_the_side_it_was_started_on(sheet, start, height):
    add_cuts(sheet, [[OVER]], start)

    (kept,) = read_lines(sheet)
    assert kept.cut
    ends = numpy.array([(0, 0.2, 0), (0.8, height, 0)])
    assert kept.points[[0, -1]] == pytest.approx(ends, abs=1e-6)
    assert [plane.axis for plane in kept.mirrors] == [0]


@pytest.mark.parametrize("below", [False, True])
def test_add_cuts_beside_the_mirror_are_kept_where_the_mesh_is(sheet, below):
    # The other side is made from this one, and only looks like it.
    sheet.wf_create_retopology.mirror_below[0] = below
    ring = Line(BESIDE.points * (-1, 0.1, 1) + [(0, 0, at / 20) for at in range(21)], closed=True)

    add_cuts(sheet, [[BESIDE]], RIGHT)
    add_cuts(sheet, [[ring]], LEFT)

    line, kept = read_lines(sheet)
    assert (line.points[:, 0] * (-1 if below else 1) > 0).all()
    assert (kept.points[:, 0] * (-1 if below else 1) > 0).all()
    # A reflection turns the other way, so that its inside stays on the same hand.
    assert kept.points[:, 2] == pytest.approx(ring.points[:: 1 if below else -1, 2])


def test_add_cuts_over_the_mirror_repeats_even_with_the_button_off(sheet):
    add_cuts(sheet, [[OVER]], RIGHT, mirrored=False)

    (cut,) = engine_cuts(sheet)
    assert not cut.alone


def test_add_cuts_beside_the_mirror_with_the_button_off_is_on_that_side_alone(sheet):
    add_cuts(sheet, [[BESIDE]], RIGHT, mirrored=False)

    (cut,) = engine_cuts(sheet)
    assert cut.alone
    assert cut.line.points == pytest.approx(BESIDE.points, abs=1e-6)


def test_add_cuts_along_the_mirror_goes_exactly_along_it(sheet):
    add_cuts(sheet, [[across((0.02, -1, 0), (-0.01, 1, 0))]], RIGHT)

    (kept,) = read_lines(sheet)
    assert kept.points[:, 0] == pytest.approx(0, abs=1e-7)
    assert not engine_cuts(sheet)[0].alone


def test_add_cuts_around_a_place_remembers_it(sheet):
    add_cuts(sheet, [[BESIDE]], RIGHT, around=True)

    assert read_lines(sheet)[0].around
    assert engine_cuts(sheet)[0].around


def test_cuts_in_engine_leaves_out_the_lines_that_only_lead(sheet):
    add_line(sheet, BESIDE, Reach(0.01, numpy.eye(3)))

    assert engine_cuts(sheet) == []


def test_cuts_in_engine_repeats_a_cut_whose_mirror_was_turned_off(sheet):
    add_cuts(sheet, [[BESIDE]], RIGHT)
    sheet.wf_create_retopology.mirror = (False, False, False)

    places = sorted(round(float(cut.line.points[0, 0]), 3) for cut in engine_cuts(sheet))

    assert places == [-0.5, 0.5]


def test_cuts_in_engine_with_a_mirror_turned_on_later_keeps_one_side(sheet):
    sheet.wf_create_retopology.mirror = (False, False, False)
    add_cuts(sheet, [[OVER]], RIGHT)
    sheet.wf_create_retopology.mirror = (True, False, False)

    (cut,) = engine_cuts(sheet)

    assert not cut.alone
    assert cut.line.points[:, 0].min() > -1e-6 or cut.line.points[:, 0].max() < 1e-6


def test_cuts_in_engine_are_in_its_space(sheet):
    add_cuts(sheet, [[BESIDE]], RIGHT)
    to_local = Matrix.Translation((1, 0, 0)) @ Matrix.Diagonal((2, 2, 2, 1))

    (cut,) = cuts_in_engine(sheet, to_local, mirrors_on(sheet))

    assert cut.line.points[:, 0] == pytest.approx((0.5 - 1) / 2)


def circle(middle: float, radius: float = 0.3) -> Line:
    angle = numpy.linspace(0, 2 * numpy.pi, 49)
    return Line(
        numpy.stack((middle + radius * numpy.cos(angle), radius * numpy.sin(angle), 0 * angle), 1),
        closed=True,
    )


def test_add_cuts_around_a_place_keeps_the_side_that_holds_more_of_it(sheet):
    # Started just across the mirror.
    assert add_cuts(sheet, [[circle(0.28)]], LEFT, around=True)

    (kept,) = read_lines(sheet)
    assert kept.points[:, 0].max() == pytest.approx(0.58, abs=1e-6)
    assert kept.points[:, 0].min() >= -1e-6


@pytest.mark.parametrize("line", [circle(0.0, 0.02), across((0.05, -1, 0), (0.05, 1, 0))])
def test_add_cuts_close_to_the_mirror_stays_where_it_was_drawn(sheet, line):
    add_cuts(sheet, [[line]], RIGHT, around=line.closed)

    (kept,) = read_lines(sheet)
    assert kept.points[:, 0].max() == pytest.approx(line.points[:, 0].max(), abs=1e-6)


def test_add_cuts_of_which_nothing_is_kept_says_so(sheet):
    assert not add_cuts(sheet, [], RIGHT)
    assert not read_lines(sheet)


def test_cuts_through_the_walls_of_one_thing_stay_together(sheet):
    behind = Line(OVER.points - (0, 0, 0.1))

    add_cuts(sheet, [[OVER, behind], [BESIDE]], RIGHT)

    assert [cut.behind for cut in read_lines(sheet)] == [False, True, False]
    assert [cut.behind for cut in engine_cuts(sheet)] == [False, True, False]


def test_a_wall_behind_without_the_one_in_front_is_a_cut_of_its_own(sheet):
    # Next to nothing of the front is on the side that is kept.
    sheet.wf_create_retopology.mirror = (False, False, False)
    add_cuts(sheet, [[across((-0.8, 0, 0), (0.01, 0, 0)), OVER]], RIGHT)
    sheet.wf_create_retopology.mirror = (True, False, False)

    (kept,) = engine_cuts(sheet)
    assert not kept.behind
