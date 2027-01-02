import math

import bpy
import numpy
import pytest
from mathutils import Matrix

from wf_create.services.flow_lines import (
    Reach,
    add_line,
    calmed,
    clear_lines,
    lines_in_engine,
    mirrors_on,
    read_lines,
)
from wf_create.services.polylines import Line
from wf_create.services.retopology import measure_sides, read_surface

pytestmark = [pytest.mark.blender, pytest.mark.usefixtures("clean_scene", "registered")]

REACH = Reach(0.05, numpy.eye(3))


@pytest.fixture
def sheet() -> bpy.types.Object:
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=20, y_subdivisions=20, size=2)
    return bpy.context.object


def across(start: tuple, end: tuple) -> Line:
    return Line(numpy.linspace(start, end, 20))


def starts(lines) -> list[tuple[float, ...]]:
    return [tuple(numpy.round(line.points[0], 3).tolist()) for line in lines]


def mirror(sheet, *axes: bool) -> None:
    sheet.wf_create_retopology.mirror = axes


def test_add_line_keeps_it_on_the_mesh(sheet):
    line = across((0.2, 0.2, 0), (0.8, 0.4, 0))

    add_line(sheet, line, REACH)

    (kept,) = read_lines(sheet)
    assert not kept.closed
    assert kept.points == pytest.approx(line.points, abs=1e-6)


def test_add_line_continues_the_one_it_starts_at(sheet):
    add_line(sheet, across((0.2, 0.2, 0), (0.5, 0.2, 0)), REACH)
    add_line(sheet, across((0.9, 0.2, 0), (0.52, 0.2, 0)), REACH)

    (whole,) = read_lines(sheet)
    assert whole.points[[0, -1], 0] == pytest.approx((0.2, 0.9))


def test_add_line_between_both_ends_closes_the_ring(sheet):
    corner = numpy.array([[0.2, 0.2, 0], [0.8, 0.2, 0], [0.8, 0.8, 0]])
    add_line(sheet, Line(corner), REACH)
    add_line(sheet, Line(numpy.array([[0.8, 0.81, 0], [0.2, 0.8, 0], [0.2, 0.21, 0]])), REACH)

    (ring,) = read_lines(sheet)
    assert ring.closed
    assert ring.points[0] == pytest.approx(ring.points[-1])


def test_add_line_that_ends_beside_the_mirror_reaches_it(sheet):
    mirror(sheet, True, False, False)

    add_line(sheet, across((0.5, 0.2, 0), (0.03, 0.2, 0)), REACH)

    (line,) = read_lines(sheet)
    assert line.points[-1, 0] == 0
    assert line.points[0, 0] == 0.5


def test_clear_lines_leaves_none(sheet):
    add_line(sheet, across((0.2, 0, 0), (0.8, 0, 0)), REACH)

    clear_lines(sheet)

    assert read_lines(sheet) == []


def test_lines_follow_an_applied_transform_and_a_new_origin(sheet):
    add_line(sheet, across((0.2, 0.4, 0), (0.8, 0.4, 0)), REACH)

    sheet.data.transform(Matrix.Translation((3, 0, 1)) @ Matrix.Diagonal((2, 1, 1, 1)))

    (line,) = read_lines(sheet)
    assert line.points[0] == pytest.approx((3.4, 0.4, 1), abs=1e-5)
    assert line.points[-1] == pytest.approx((4.6, 0.4, 1), abs=1e-5)


@pytest.mark.parametrize("solid", ["cylinder", "cone", "torus", "uv_sphere"])
def test_lines_follow_a_new_origin_and_scale_on_any_solid(solid):
    getattr(bpy.ops.mesh, f"primitive_{solid}_add")()
    mesh = bpy.context.object
    add_line(mesh, across((0.1, 0.2, -0.7), (0.3, 0.1, 0.8)), REACH)

    mesh.data.transform(Matrix.Translation((0, 0, 2)) @ Matrix.Diagonal((1, 1, 3, 1)))

    line = read_lines(mesh)[0]
    assert line.points[0] == pytest.approx((0.1, 0.2, -0.1), abs=1e-4)
    assert line.points[-1] == pytest.approx((0.3, 0.1, 4.4), abs=1e-4)


def test_lines_stay_when_the_mesh_loses_every_vertex(sheet):
    add_line(sheet, across((0.2, 0.4, 0), (0.8, 0.4, 0)), REACH)
    sheet.data.clear_geometry()

    assert read_lines(sheet)[0].points[0] == pytest.approx((0.2, 0.4, 0), abs=1e-6)

    add_line(sheet, across((0.2, 0.8, 0), (0.8, 0.8, 0)), REACH)
    assert len(read_lines(sheet)) == 2


def test_lines_stay_when_the_mesh_is_sculpted(sheet):
    add_line(sheet, across((0.2, 0.4, 0), (0.8, 0.4, 0)), REACH)

    sheet.data.vertices[0].co.z = 0.5

    assert read_lines(sheet)[0].points[0] == pytest.approx((0.2, 0.4, 0), abs=1e-6)


def test_a_line_on_one_side_alone_does_not_continue_one_with_a_reflection(sheet):
    mirror(sheet, True, False, False)
    add_line(sheet, across((0.2, 0.4, 0), (0.5, 0.4, 0)), REACH)

    add_line(sheet, across((0.5, 0.4, 0), (0.8, 0.4, 0)), REACH, mirrored=False)

    assert len(read_lines(sheet)) == 2


def test_lines_in_engine_bring_the_reflections_of_a_mirror_that_is_off(sheet):
    mirror(sheet, True, False, False)
    add_line(sheet, across((0.2, 0.4, 0), (0.8, 0.4, 0)), REACH)

    # The quads are reflected, and the lines with them.
    assert starts(lines_in_engine(sheet, Matrix(), mirrors_on(sheet))) == [(0.2, 0.4, 0)]

    mirror(sheet, False, False, False)
    assert starts(lines_in_engine(sheet, Matrix(), mirrors_on(sheet))) == [
        (0.2, 0.4, 0),
        (-0.2, 0.4, 0),
    ]


def test_lines_in_engine_leave_out_what_was_drawn_only_on_the_side_that_is_not_kept(sheet):
    mirror(sheet, True, False, False)
    add_line(sheet, across((-0.6, 0.4, 0), (-0.2, 0.4, 0)), REACH, mirrored=False)
    add_line(sheet, across((-0.4, 0.1, 0), (0.4, 0.1, 0)), REACH, mirrored=False)

    (kept,) = lines_in_engine(sheet, Matrix(), mirrors_on(sheet))
    assert (kept.points[:, 0].min(), kept.points[:, 0].max()) == pytest.approx((0, 0.4))

    sheet.wf_create_retopology.mirror_below = (True, False, False)
    first, second = lines_in_engine(sheet, Matrix(), mirrors_on(sheet))
    assert first.points[0] == pytest.approx((-0.6, 0.4, 0))
    assert (second.points[:, 0].min(), second.points[:, 0].max()) == pytest.approx((-0.4, 0))


def test_lines_in_engine_are_in_the_space_of_the_surface(sheet):
    add_line(sheet, across((0.2, 0.4, 0), (0.8, 0.4, 0)), REACH)

    (line,) = lines_in_engine(sheet, Matrix.Diagonal((2, 2, 2, 1)), mirrors_on(sheet))

    assert line.points[0] == pytest.approx((0.1, 0.2, 0))


def test_calmed_takes_the_shakes_out_and_stays_on_the_mesh(sheet):
    x = numpy.linspace(-0.8, 0.8, 200)
    shaken = numpy.stack((x, 0.01 * numpy.sin(x * 150), numpy.full_like(x, 0.2)), axis=1)

    line = calmed(shaken, False, 0.02, sheet)

    # Both ends stay where the hand put them.
    assert numpy.abs(line.points[2:-2, 1]).max() < 0.001
    assert numpy.abs(line.points[:, 2]).max() < 1e-6
    assert line.points[[0, -1], 0] == pytest.approx((-0.8, 0.8), abs=0.02)


def test_lines_in_engine_join_the_mirrors_that_are_on_with_those_that_are_off(sheet):
    mirror(sheet, True, False, False)
    add_line(sheet, across((0.2, -0.4, 0), (0.8, 0.4, 0)), REACH)

    mirror(sheet, False, True, False)

    # Reflected across X, which is off now, and cut at Y, where only the negative side is kept.
    first, second = lines_in_engine(sheet, Matrix(), mirrors_on(sheet))
    assert first.points[[0, -1]] == pytest.approx(numpy.array([[0.2, -0.4, 0], [0.5, 0, 0]]))
    assert second.points == pytest.approx(first.points * (-1, 1, 1))


@pytest.fixture
def ball() -> bpy.types.Object:
    # Alike on both sides of X alone, once its front is pulled out of the middle.
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16)
    ball = bpy.context.object
    for vertex in ball.data.vertices:
        vertex.co.y *= 1.6 if vertex.co.y > 0 else 1
        vertex.co.z *= 1.4 if vertex.co.z > 0 else 1
    measured(ball)
    return ball


def measured(obj: bpy.types.Object) -> None:
    bpy.context.view_layer.update()
    measure_sides(obj, read_surface(obj, bpy.context.evaluated_depsgraph_get()))


def test_a_mirrored_line_goes_along_when_a_rotation_is_applied(ball):
    add_line(ball, across((0.4, 0.5, 0.2), (0.4, 0.9, 0.2)), REACH)
    assert tuple(ball.wf_create_retopology.mirror) == (True, False, False)

    ball.data.transform(Matrix.Rotation(math.pi / 2, 4, "Z"))
    measured(ball)

    assert tuple(ball.wf_create_retopology.mirror) == (False, True, False)
    (line,) = read_lines(ball)
    assert [plane.axis for plane in line.mirrors] == [1]
    assert len(lines_in_engine(ball, Matrix(), mirrors_on(ball))) == 1


def test_a_line_turned_to_a_slant_goes_on_alone(ball):
    add_line(ball, across((0.4, 0.5, 0.2), (0.4, 0.9, 0.2)), REACH)
    mirror(ball, False, False, False)

    ball.data.transform(Matrix.Rotation(0.5, 4, "Z"))

    assert read_lines(ball)[0].mirrors == ()


def test_the_reflection_of_a_line_stays_when_the_middle_of_the_mesh_moves(sheet):
    settings = sheet.wf_create_retopology
    settings.mirror_at[0] = 0.2
    mirror(sheet, True, False, False)
    add_line(sheet, across((0.3, 0.4, 0), (0.8, 0.4, 0)), REACH)

    settings.mirror_at[0] = 0.6
    assert [plane.place for plane in read_lines(sheet)[0].mirrors] == pytest.approx([0.6])

    mirror(sheet, False, False, False)
    assert [plane.place for plane in read_lines(sheet)[0].mirrors] == pytest.approx([0.2])


def test_the_reflection_of_a_line_moves_with_an_applied_transform(sheet):
    mirror(sheet, True, False, False)
    add_line(sheet, across((0.2, 0.4, 0), (0.8, 0.4, 0)), REACH)
    mirror(sheet, False, False, False)

    sheet.data.transform(Matrix.Translation((3, 0, 1)) @ Matrix.Diagonal((-2, 1, 1, 1)))

    (plane,) = read_lines(sheet)[0].mirrors
    assert (plane.axis, plane.place) == (0, pytest.approx(3, abs=1e-5))


def test_the_mirrors_of_a_line_survive_an_edit_of_the_lines(sheet):
    sheet.wf_create_retopology.mirror_at[0] = 0.1
    mirror(sheet, True, False, False)
    add_line(sheet, across((0.3, 0.4, 0), (0.8, 0.4, 0)), REACH)
    mirror(sheet, False, False, False)

    add_line(sheet, across((0.3, 0.8, 0), (0.8, 0.8, 0)), REACH)

    first, second = read_lines(sheet)
    assert [plane.place for plane in first.mirrors] == pytest.approx([0.1])
    assert second.mirrors == ()
