import bpy
import numpy
import pytest
from mathutils import Matrix, Vector

from wf_create.services.flow_lines import (
    Reach,
    add_line,
    calmed,
    clear_lines,
    landing,
    line_near,
    remove_line,
    shown_lines,
)
from wf_create.services.polylines import Line
from wf_create.services.saved_lines import Kind, lines_in_engine, read_lines, store_lines

pytestmark = [pytest.mark.blender, pytest.mark.usefixtures("clean_scene", "registered")]

REACH = Reach(0.05, numpy.eye(3))


@pytest.fixture
def sheet() -> bpy.types.Object:
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=20, y_subdivisions=20, size=2)
    return bpy.context.object


def across(start: tuple, end: tuple) -> Line:
    return Line(numpy.linspace(start, end, 20))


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
    sheet.wf_create_retopology.mirror = (True, False, False)

    add_line(sheet, across((0.5, 0.2, 0), (0.03, 0.2, 0)), REACH)

    (line,) = read_lines(sheet)
    assert line.points[-1, 0] == 0
    assert line.points[0, 0] == 0.5


def test_remove_line_takes_only_that_one(sheet):
    for height in (-0.5, 0.0, 0.5):
        add_line(sheet, across((0.2, height, 0), (0.8, height, 0)), REACH)

    remove_line(sheet, 1)

    assert [line.points[0, 1] for line in read_lines(sheet)] == [-0.5, 0.5]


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


def test_shown_lines_come_with_their_reflections(sheet):
    sheet.wf_create_retopology.mirror = (True, True, False)
    add_line(sheet, across((0.2, 0.4, 0), (0.8, 0.4, 0)), REACH)

    starts = [tuple(numpy.round(line.points[0], 3)) for _, line in shown_lines(sheet)]

    assert starts == [(0.2, 0.4, 0), (-0.2, 0.4, 0), (0.2, -0.4, 0), (-0.2, -0.4, 0)]


def test_line_near_finds_a_line_by_its_reflection(sheet):
    sheet.wf_create_retopology.mirror = (True, False, False)
    add_line(sheet, across((0.2, 0.4, 0), (0.8, 0.4, 0)), REACH)

    assert line_near(shown_lines(sheet), Vector((-0.5, 0.41, 0)), REACH) == 0
    assert line_near(shown_lines(sheet), Vector((-0.5, 0.9, 0)), REACH) is None


def test_line_near_finds_a_line_between_two_of_its_points(sheet):
    add_line(sheet, Line(numpy.array([[-0.8, 0.4, 0], [0.8, 0.4, 0]])), REACH)

    assert line_near(shown_lines(sheet), Vector((0.1, 0.41, 0)), REACH) == 0


def test_close_is_measured_as_seen_in_the_scene(sheet):
    # Ten times wider than it is tall in the scene.
    stretched = Reach(0.05, numpy.diag((10.0, 1.0, 1.0)))
    add_line(sheet, across((0.2, -0.5, 0), (0.2, 0.5, 0)), stretched)

    assert line_near(shown_lines(sheet), Vector((0.22, 0, 0)), stretched) is None
    assert landing(sheet, Vector((0.22, 0, 0)), stretched) is None
    assert line_near(shown_lines(sheet), Vector((0.204, 0, 0)), stretched) == 0
    assert landing(sheet, Vector((0.204, 0, 0)), stretched) == pytest.approx((0.2, 0, 0))


def test_lines_in_engine_are_in_the_space_of_the_surface(sheet):
    add_line(sheet, across((0.2, 0.4, 0), (0.8, 0.4, 0)), REACH)

    (line,) = lines_in_engine(sheet, Matrix.Diagonal((2, 2, 2, 1)))

    assert line.points[0] == pytest.approx((0.1, 0.2, 0))


def test_calmed_takes_the_shakes_out_and_stays_on_the_mesh(sheet):
    x = numpy.linspace(-0.8, 0.8, 200)
    shaken = numpy.stack((x, 0.01 * numpy.sin(x * 150), numpy.full_like(x, 0.2)), axis=1)

    line = calmed(shaken, False, 0.02, sheet)

    # Both ends stay where the hand put them.
    assert numpy.abs(line.points[2:-2, 1]).max() < 0.001
    assert numpy.abs(line.points[:, 2]).max() < 1e-6
    assert line.points[[0, -1], 0] == pytest.approx((-0.8, 0.8), abs=0.02)


def test_erased_creases_go_along_with_the_mesh_beside_the_drawn_lines(sheet):
    add_line(sheet, across((0.2, 0.2, 0), (0.8, 0.2, 0)), REACH)
    sheet.data.transform(Matrix.Translation((1, 0, 0)))

    store_lines(sheet, [across((1.0, 0.5, 0), (1.5, 0.5, 0))], Kind.ERASED)
    sheet.data.transform(Matrix.Translation((1, 0, 0)))

    assert read_lines(sheet)[0].points[0] == pytest.approx((2.2, 0.2, 0), abs=1e-5)
    assert read_lines(sheet, Kind.ERASED)[0].points[0] == pytest.approx((2, 0.5, 0), abs=1e-5)
