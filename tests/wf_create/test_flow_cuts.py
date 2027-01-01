import bpy
import numpy
import pytest
from mathutils import Matrix

from wf_create.services.flow_cuts import add_cuts, cuts_in_engine
from wf_create.services.flow_lines import Reach, add_line, mirrors_on, read_lines
from wf_create.services.polylines import Line
from wf_create.services.sections import Cut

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


@pytest.mark.parametrize(("start", "side"), [(RIGHT, 1), (LEFT, -1)])
def test_add_cuts_over_the_mirror_keeps_the_side_it_was_started_on(sheet, start, side):
    add_cuts(sheet, [OVER], start)

    (kept,) = read_lines(sheet)
    assert kept.cut
    assert (kept.points[:, 0] * side >= -1e-6).all()
    assert [plane.axis for plane in kept.mirrors] == [0]


def test_add_cuts_over_the_mirror_repeats_even_with_the_button_off(sheet):
    add_cuts(sheet, [OVER], RIGHT, mirrored=False)

    (cut,) = engine_cuts(sheet)
    assert not cut.alone


def test_add_cuts_beside_the_mirror_with_the_button_off_is_on_that_side_alone(sheet):
    add_cuts(sheet, [BESIDE], RIGHT, mirrored=False)

    (cut,) = engine_cuts(sheet)
    assert cut.alone
    assert cut.line.points == pytest.approx(BESIDE.points, abs=1e-6)


def test_add_cuts_along_the_mirror_goes_exactly_along_it(sheet):
    add_cuts(sheet, [across((0.02, -1, 0), (-0.01, 1, 0))], RIGHT)

    (kept,) = read_lines(sheet)
    assert kept.points[:, 0] == pytest.approx(0, abs=1e-7)
    assert not engine_cuts(sheet)[0].alone


def test_add_cuts_around_a_place_remembers_it(sheet):
    add_cuts(sheet, [BESIDE], RIGHT, around=True)

    assert read_lines(sheet)[0].around
    assert engine_cuts(sheet)[0].around


def test_cuts_in_engine_leaves_out_the_lines_that_only_lead(sheet):
    add_line(sheet, BESIDE, Reach(0.01, numpy.eye(3)))

    assert engine_cuts(sheet) == []


def test_cuts_in_engine_repeats_a_cut_whose_mirror_was_turned_off(sheet):
    add_cuts(sheet, [BESIDE], RIGHT)
    sheet.wf_create_retopology.mirror = (False, False, False)

    places = sorted(round(float(cut.line.points[0, 0]), 3) for cut in engine_cuts(sheet))

    assert places == [-0.5, 0.5]


def test_cuts_in_engine_with_a_mirror_turned_on_later_keeps_one_side(sheet):
    sheet.wf_create_retopology.mirror = (False, False, False)
    add_cuts(sheet, [OVER], RIGHT)
    sheet.wf_create_retopology.mirror = (True, False, False)

    (cut,) = engine_cuts(sheet)

    assert not cut.alone
    assert cut.line.points[:, 0].min() > -1e-6 or cut.line.points[:, 0].max() < 1e-6


def test_cuts_in_engine_are_in_its_space(sheet):
    add_cuts(sheet, [BESIDE], RIGHT)
    to_local = Matrix.Translation((1, 0, 0)) @ Matrix.Diagonal((2, 2, 2, 1))

    (cut,) = cuts_in_engine(sheet, to_local, mirrors_on(sheet))

    assert cut.line.points[:, 0] == pytest.approx((0.5 - 1) / 2)
