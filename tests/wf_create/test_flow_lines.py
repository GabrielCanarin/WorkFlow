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
    lines_in_engine,
    lines_near,
    read_lines,
    reflections,
    remove_lines,
    shown_lines,
    shown_on,
)
from wf_create.services.polylines import Line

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


def test_remove_lines_takes_only_that_one(sheet):
    for height in (-0.5, 0.0, 0.5):
        add_line(sheet, across((0.2, height, 0), (0.8, height, 0)), REACH)

    remove_lines(sheet, {1})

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
    mirror(sheet, True, True, False)
    add_line(sheet, across((0.2, 0.4, 0), (0.8, 0.4, 0)), REACH)

    assert starts(shown_lines(sheet)) == [
        (0.2, 0.4, 0),
        (-0.2, 0.4, 0),
        (0.2, -0.4, 0),
        (-0.2, -0.4, 0),
    ]


def test_a_line_keeps_its_reflection_when_the_mirror_is_turned_off(sheet):
    mirror(sheet, True, False, False)
    add_line(sheet, across((0.2, 0.4, 0), (0.8, 0.4, 0)), REACH)

    mirror(sheet, False, False, False)

    assert starts(shown_lines(sheet)) == [(0.2, 0.4, 0), (-0.2, 0.4, 0)]


def test_a_line_drawn_on_one_side_alone_leaves_the_others_reflected(sheet):
    mirror(sheet, True, False, False)
    add_line(sheet, across((0.2, 0.4, 0), (0.8, 0.4, 0)), REACH)

    add_line(sheet, across((0.2, -0.4, 0), (0.8, -0.4, 0)), REACH, mirrored=False)

    assert starts(shown_lines(sheet)) == [(0.2, 0.4, 0), (0.2, -0.4, 0), (-0.2, 0.4, 0)]


def test_a_line_drawn_without_a_mirror_stays_alone_when_one_is_turned_on(sheet):
    add_line(sheet, across((0.2, 0.4, 0), (0.8, 0.4, 0)), REACH)

    mirror(sheet, True, False, False)

    assert starts(shown_lines(sheet)) == [(0.2, 0.4, 0)]


def test_a_line_saved_before_each_one_had_its_own_mirror_follows_the_one_of_the_mesh(sheet):
    add_line(sheet, across((0.2, 0.4, 0), (0.8, 0.4, 0)), REACH)
    sheet.wf_create_retopology.lines[0].property_unset("mirror")

    mirror(sheet, True, False, False)

    assert starts(shown_lines(sheet)) == [(0.2, 0.4, 0), (-0.2, 0.4, 0)]


def test_a_line_on_one_side_alone_does_not_continue_one_with_a_reflection(sheet):
    mirror(sheet, True, False, False)
    add_line(sheet, across((0.2, 0.4, 0), (0.5, 0.4, 0)), REACH)

    add_line(sheet, across((0.5, 0.4, 0), (0.8, 0.4, 0)), REACH, mirrored=False)

    assert len(read_lines(sheet)) == 2


def test_a_line_on_one_side_alone_does_not_reach_for_the_mirror(sheet):
    mirror(sheet, True, False, False)
    near = Vector((0.03, 0.2, 0))

    add_line(sheet, across((0.5, 0.2, 0), (0.03, 0.2, 0)), REACH, mirrored=False)

    assert read_lines(sheet)[0].points[-1, 0] == pytest.approx(0.03)
    clear_lines(sheet)
    assert landing(sheet, near, REACH, mirrored=False) is None
    assert landing(sheet, near, REACH) == pytest.approx((0, 0.2, 0))


def test_lines_near_finds_a_line_with_its_reflections(sheet):
    mirror(sheet, True, False, False)
    add_line(sheet, across((0.2, -0.4, 0), (0.8, -0.4, 0)), REACH)
    add_line(sheet, across((0.2, 0.4, 0), (0.8, 0.4, 0)), REACH)

    assert lines_near(sheet, Vector((-0.5, 0.41, 0)), REACH) == {1, 3}
    assert lines_near(sheet, Vector((-0.5, 0.41, 0)), REACH, mirrored=False) == {3}
    assert lines_near(sheet, Vector((-0.5, 0.9, 0)), REACH) == set()


def test_lines_near_finds_a_line_between_two_of_its_points(sheet):
    add_line(sheet, Line(numpy.array([[-0.8, 0.4, 0], [0.8, 0.4, 0]])), REACH)

    assert lines_near(sheet, Vector((0.1, 0.41, 0)), REACH) == {0}


@pytest.mark.parametrize(("side", "left"), [(0, (-0.2, 0.4, 0)), (1, (0.2, 0.4, 0))])
def test_remove_lines_on_one_side_leaves_the_other(sheet, side, left):
    mirror(sheet, True, False, False)
    add_line(sheet, across((0.2, 0.4, 0), (0.8, 0.4, 0)), REACH)

    remove_lines(sheet, {side})

    assert starts(shown_lines(sheet)) == [left]


def test_lines_in_engine_bring_the_reflections_of_a_mirror_that_is_off(sheet):
    mirror(sheet, True, False, False)
    add_line(sheet, across((0.2, 0.4, 0), (0.8, 0.4, 0)), REACH)

    # The quads are reflected, and the lines with them.
    assert starts(lines_in_engine(sheet, Matrix())) == [(0.2, 0.4, 0)]

    mirror(sheet, False, False, False)
    assert starts(lines_in_engine(sheet, Matrix())) == [(0.2, 0.4, 0), (-0.2, 0.4, 0)]


def test_lines_in_engine_leave_out_what_was_drawn_only_on_the_side_that_is_not_kept(sheet):
    mirror(sheet, True, False, False)
    add_line(sheet, across((-0.6, 0.4, 0), (-0.2, 0.4, 0)), REACH, mirrored=False)
    add_line(sheet, across((-0.4, 0.1, 0), (0.4, 0.1, 0)), REACH, mirrored=False)

    (kept,) = lines_in_engine(sheet, Matrix())
    assert (kept.points[:, 0].min(), kept.points[:, 0].max()) == pytest.approx((0, 0.4))

    sheet.wf_create_retopology.mirror_below = (True, False, False)
    first, second = lines_in_engine(sheet, Matrix())
    assert first.points[0] == pytest.approx((-0.6, 0.4, 0))
    assert (second.points[:, 0].min(), second.points[:, 0].max()) == pytest.approx((-0.4, 0))


def test_close_is_measured_as_seen_in_the_scene(sheet):
    # Ten times wider than it is tall in the scene.
    stretched = Reach(0.05, numpy.diag((10.0, 1.0, 1.0)))
    add_line(sheet, across((0.2, -0.5, 0), (0.2, 0.5, 0)), stretched)

    assert lines_near(sheet, Vector((0.22, 0, 0)), stretched) == set()
    assert landing(sheet, Vector((0.22, 0, 0)), stretched) is None
    assert lines_near(sheet, Vector((0.204, 0, 0)), stretched) == {0}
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


def two_walls(heights: tuple[float, float], thickness: float = 0.02) -> bpy.types.Object:
    # A sheet at each side of the middle, each with a wall below that faces down.
    corners, faces = [], []
    for low, height in ((-1, heights[0]), (0, heights[1])):
        for up, turned in ((height, False), (height - thickness, True)):
            first = len(corners)
            corners += [(low + x, y, up) for x, y in ((0, -1), (1, -1), (1, 1), (0, 1))]
            face = range(first, first + 4)
            faces.append(tuple(reversed(face)) if turned else tuple(face))
    mesh = bpy.data.meshes.new("Walls")
    mesh.from_pydata(corners, [], faces)
    walls = bpy.data.objects.new("Walls", mesh)
    bpy.context.collection.objects.link(walls)
    bpy.context.view_layer.update()
    return walls


def seen(obj: bpy.types.Object) -> bpy.types.Object:
    return obj.evaluated_get(bpy.context.evaluated_depsgraph_get())


def folded(profile: list[tuple[float, float]]) -> bpy.types.Object:
    # A strip along Y with this outline, seen from the front, that is alike on both sides.
    corners = [(x, y, z) for x, z in profile for y in (-1, 1)]
    faces = [(2 * at + 2, 2 * at + 3, 2 * at + 1, 2 * at) for at in range(len(profile) - 1)]
    mesh = bpy.data.meshes.new("Folded")
    mesh.from_pydata(corners, [], [tuple(reversed(face)) for face in faces])
    strip = bpy.data.objects.new("Folded", mesh)
    bpy.context.collection.objects.link(strip)
    mirror(strip, True, False, False)
    bpy.context.view_layer.update()
    return strip


@pytest.mark.parametrize(
    ("profile", "x", "z"),
    [
        # Under a ceiling, right beside the wall it ends at.
        ([(-0.5, -0.5), (-0.5, 0), (0.5, 0), (0.5, -0.5)], 0.49, 0),
        # Between two legs, closer to each other than what is looked for around.
        ([(-0.5, 0), (-0.01, 0), (-0.01, 1), (0.01, 1), (0.01, 0), (0.5, 0)], 0.01, 0.5),
    ],
)
def test_the_reflection_on_a_mesh_that_is_alike_is_exact(profile, x, z):
    strip = folded(profile)
    add_line(strip, across((x, -0.5, z), (x, 0.5, z)), Reach(1e-3, numpy.eye(3)))

    drawn, other = shown_on(strip, seen(strip))

    assert other == pytest.approx(drawn * (-1, 1, 1), abs=1e-5)


@pytest.mark.parametrize("other", [0.02, 0.015, -0.02])
def test_a_reflection_lies_on_the_wall_that_faces_the_same_way(other):
    walls = two_walls((other, 0.0))
    mirror(walls, True, False, False)
    add_line(walls, across((0.2, 0.4, 0), (0.8, 0.4, 0)), REACH)

    drawn, reflection = shown_on(walls, seen(walls))

    assert drawn == pytest.approx(read_lines(walls)[0].points)
    assert reflection[:, 2] == pytest.approx(other, abs=1e-6)
    assert reflection[:, 0] == pytest.approx(-drawn[:, 0], abs=1e-6)


def test_reflections_of_a_line_being_drawn_lie_on_the_other_side():
    walls = two_walls((0.02, 0.0))
    points = across((0.2, 0.4, 0), (0.8, 0.4, 0)).points
    assert reflections(walls, points, seen(walls)) == []

    mirror(walls, True, False, False)

    (other,) = reflections(walls, points, seen(walls))
    assert other == pytest.approx(points * (-1, 1, 1) + (0, 0, 0.02), abs=1e-6)


def test_the_reflection_of_a_ring_stays_closed():
    bpy.ops.mesh.primitive_uv_sphere_add()
    ball = bpy.context.object
    mirror(ball, True, False, False)
    turn = numpy.linspace(0, 2 * numpy.pi, 20)
    ring = numpy.stack((0.8 + 0 * turn, 0.6 * numpy.cos(turn), 0.6 * numpy.sin(turn)), axis=1)
    ring[-1] = ring[0]
    add_line(ball, Line(ring, True), REACH)

    _, other = shown_on(ball, seen(ball))

    assert other[0] == pytest.approx(other[-1], abs=1e-9)


def test_a_line_that_only_started_has_a_reflection():
    walls = two_walls((0.02, 0.0))
    mirror(walls, True, False, False)

    (other,) = reflections(walls, numpy.array([[0.2, 0.4, 0]]), seen(walls))

    assert other == pytest.approx(numpy.array([[-0.2, 0.4, 0.02]]), abs=1e-6)
