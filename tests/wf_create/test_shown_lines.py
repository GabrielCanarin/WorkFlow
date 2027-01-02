import bpy
import numpy
import pytest
from mathutils import Vector

from wf_create import flow_on_screen
from wf_create.flow_on_screen import lines_on_screen
from wf_create.services.flow_cuts import add_cuts
from wf_create.services.flow_lines import Reach, add_line, clear_lines, mirrors_on, read_lines
from wf_create.services.polylines import Line
from wf_create.services.shown_lines import (
    landing,
    lines_near,
    reflections,
    remove_lines,
    shown_lines,
)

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


def shown(obj: bpy.types.Object) -> list:
    return shown_lines(obj, seen(obj))


def test_remove_lines_takes_only_that_one(sheet):
    for height in (-0.5, 0.0, 0.5):
        add_line(sheet, across((0.2, height, 0), (0.8, height, 0)), REACH)

    remove_lines(sheet, shown(sheet), {1})

    assert [line.points[0, 1] for line in read_lines(sheet)] == [-0.5, 0.5]


def test_shown_lines_come_with_their_reflections(sheet):
    mirror(sheet, True, True, False)
    add_line(sheet, across((0.2, 0.4, 0), (0.8, 0.4, 0)), REACH)

    assert starts(shown(sheet)) == [
        (0.2, 0.4, 0),
        (-0.2, 0.4, 0),
        (0.2, -0.4, 0),
        (-0.2, -0.4, 0),
    ]


def test_a_line_keeps_its_reflection_when_the_mirror_is_turned_off(sheet):
    mirror(sheet, True, False, False)
    add_line(sheet, across((0.2, 0.4, 0), (0.8, 0.4, 0)), REACH)

    mirror(sheet, False, False, False)

    assert starts(shown(sheet)) == [(0.2, 0.4, 0), (-0.2, 0.4, 0)]


def test_a_line_drawn_on_one_side_alone_leaves_the_others_reflected(sheet):
    mirror(sheet, True, False, False)
    add_line(sheet, across((0.2, 0.4, 0), (0.8, 0.4, 0)), REACH)

    add_line(sheet, across((0.2, -0.4, 0), (0.8, -0.4, 0)), REACH, mirrored=False)

    assert starts(shown(sheet)) == [(0.2, 0.4, 0), (0.2, -0.4, 0), (-0.2, 0.4, 0)]


def test_a_line_drawn_without_a_mirror_stays_alone_when_one_is_turned_on(sheet):
    add_line(sheet, across((0.2, 0.4, 0), (0.8, 0.4, 0)), REACH)

    mirror(sheet, True, False, False)

    assert starts(shown(sheet)) == [(0.2, 0.4, 0)]


def test_a_line_saved_before_each_one_had_its_own_mirror_follows_the_one_of_the_mesh(sheet):
    add_line(sheet, across((0.2, 0.4, 0), (0.8, 0.4, 0)), REACH)
    sheet.wf_create_retopology.lines[0].property_unset("mirror")

    mirror(sheet, True, False, False)

    assert starts(shown(sheet)) == [(0.2, 0.4, 0), (-0.2, 0.4, 0)]


def test_a_line_on_one_side_alone_does_not_reach_for_the_mirror(sheet):
    mirror(sheet, True, False, False)
    near = Vector((0.03, 0.2, 0))

    add_line(sheet, across((0.5, 0.2, 0), (0.03, 0.2, 0)), REACH, mirrored=False)

    assert read_lines(sheet)[0].points[-1, 0] == pytest.approx(0.03)
    clear_lines(sheet)
    assert landing(shown(sheet), (), near, REACH) is None
    assert landing(shown(sheet), mirrors_on(sheet), near, REACH) == pytest.approx((0, 0.2, 0))


def test_lines_near_finds_a_line_with_its_reflections(sheet):
    mirror(sheet, True, False, False)
    add_line(sheet, across((0.2, -0.4, 0), (0.8, -0.4, 0)), REACH)
    add_line(sheet, across((0.2, 0.4, 0), (0.8, 0.4, 0)), REACH)

    assert lines_near(shown(sheet), Vector((-0.5, 0.41, 0)), REACH) == {1, 3}
    assert lines_near(shown(sheet), Vector((-0.5, 0.41, 0)), REACH, mirrored=False) == {3}
    assert lines_near(shown(sheet), Vector((-0.5, 0.9, 0)), REACH) == set()


def test_lines_near_finds_a_line_between_two_of_its_points(sheet):
    add_line(sheet, Line(numpy.array([[-0.8, 0.4, 0], [0.8, 0.4, 0]])), REACH)

    assert lines_near(shown(sheet), Vector((0.1, 0.41, 0)), REACH) == {0}


@pytest.mark.parametrize(("side", "left"), [(0, (-0.2, 0.4, 0)), (1, (0.2, 0.4, 0))])
def test_remove_lines_on_one_side_leaves_the_other(sheet, side, left):
    mirror(sheet, True, False, False)
    add_line(sheet, across((0.2, 0.4, 0), (0.8, 0.4, 0)), REACH)

    remove_lines(sheet, shown(sheet), {side})

    assert starts(shown(sheet)) == [left]


def through_two_walls(sheet, *others: Line) -> None:
    front = across((0.2, 0.4, 0), (0.8, 0.4, 0))
    behind = across((0.2, 0.45, 0), (0.8, 0.45, 0))
    add_cuts(sheet, [[front, behind], *([line] for line in others)], front.points[0])


def test_erasing_a_cut_erases_it_behind_as_well(sheet):
    mirror(sheet, True, False, False)
    through_two_walls(sheet, across((0.2, -0.4, 0), (0.8, -0.4, 0)))
    lines = shown(sheet)

    remove_lines(
        sheet, lines, lines_near(lines, Vector((-0.5, 0.45, 0)), Reach(0.02, numpy.eye(3)))
    )

    assert starts(read_lines(sheet)) == [(0.2, -0.4, 0)]


def test_erasing_a_cut_on_one_side_leaves_it_through_both_walls_on_the_other(sheet):
    mirror(sheet, True, False, False)
    through_two_walls(sheet)
    lines = shown(sheet)
    near = lines_near(lines, Vector((-0.5, 0.4, 0)), Reach(0.02, numpy.eye(3)), mirrored=False)

    remove_lines(sheet, lines, near)

    assert starts(read_lines(sheet)) == [(0.2, 0.4, 0), (0.2, 0.45, 0)]
    assert [line.behind for line in read_lines(sheet)] == [False, True]


def test_the_reflection_of_an_outline_has_its_inside_on_the_same_hand(sheet):
    mirror(sheet, True, False, False)
    angle = numpy.linspace(0, 2 * numpy.pi, 33)
    ring = numpy.stack((0.5 + 0.2 * numpy.cos(angle), 0.2 * numpy.sin(angle), 0 * angle), axis=1)
    add_cuts(sheet, [[Line(ring, closed=True)]], ring[0], around=True)
    lines = shown(sheet)

    remove_lines(sheet, lines, {0})

    (left,) = read_lines(sheet)
    x, y = (left.points - left.points[:-1].mean(axis=0))[:, :2].T
    assert (x[:-1] * y[1:] - x[1:] * y[:-1]).sum() > 0


def test_close_is_measured_as_seen_in_the_scene(sheet):
    # Ten times wider than it is tall in the scene.
    stretched = Reach(0.05, numpy.diag((10.0, 1.0, 1.0)))
    add_line(sheet, across((0.2, -0.5, 0), (0.2, 0.5, 0)), stretched)

    assert lines_near(shown(sheet), Vector((0.22, 0, 0)), stretched) == set()
    assert landing(shown(sheet), (), Vector((0.22, 0, 0)), stretched) is None
    assert lines_near(shown(sheet), Vector((0.204, 0, 0)), stretched) == {0}
    assert landing(shown(sheet), (), Vector((0.204, 0, 0)), stretched) == pytest.approx((0.2, 0, 0))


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

    drawn, other = (line.points for line in shown(strip))

    assert other == pytest.approx(drawn * (-1, 1, 1), abs=1e-5)


@pytest.mark.parametrize("other", [0.02, 0.015, -0.02])
def test_a_reflection_lies_on_the_wall_that_faces_the_same_way(other):
    walls = two_walls((other, 0.0))
    mirror(walls, True, False, False)
    add_line(walls, across((0.2, 0.4, 0), (0.8, 0.4, 0)), REACH)

    drawn, reflection = (line.points for line in shown(walls))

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

    _, other = (line.points for line in shown(ball))

    assert other[0] == pytest.approx(other[-1], abs=1e-9)


def test_a_line_that_only_started_has_a_reflection():
    walls = two_walls((0.02, 0.0))
    mirror(walls, True, False, False)

    (other,) = reflections(walls, numpy.array([[0.2, 0.4, 0]]), seen(walls))

    assert other == pytest.approx(numpy.array([[-0.2, 0.4, 0.02]]), abs=1e-6)


def test_what_is_left_of_a_line_stays_where_it_was_shown():
    walls = two_walls((0.02, 0.0))
    mirror(walls, True, False, False)
    add_line(walls, across((0.2, 0.4, 0), (0.8, 0.4, 0)), REACH)

    remove_lines(walls, shown(walls), {0})

    assert read_lines(walls)[0].points[:, 2] == pytest.approx(0.02, abs=1e-6)


def test_a_reflection_is_found_where_it_is_shown():
    walls, close = two_walls((0.02, 0.0)), Reach(0.01, numpy.eye(3))
    mirror(walls, True, False, False)
    add_line(walls, across((0.2, 0.4, 0), (0.8, 0.4, 0)), close)
    there = Vector((-0.5, 0.4, 0.02))

    assert lines_near(shown(walls), there, close) == {0, 1}
    assert landing(shown(walls), (), there, close) == pytest.approx(there, abs=1e-6)


def test_a_reflection_with_nothing_across_stays_where_it_is_reflected():
    walls = two_walls((0.5, 0.0))
    mirror(walls, True, False, False)
    add_line(walls, across((0.2, 0.4, 0), (0.8, 0.4, 0)), REACH)

    drawn, other = (line.points for line in shown(walls))

    assert other == pytest.approx(drawn * (-1, 1, 1))


def test_lines_of_a_mesh_without_faces_are_only_reflected(sheet):
    mirror(sheet, True, False, False)
    add_line(sheet, across((0.2, 0.4, 0), (0.8, 0.4, 0)), REACH)
    sheet.data.clear_geometry()
    bpy.context.view_layer.update()

    assert starts(shown(sheet)) == [(0.2, 0.4, 0), (-0.2, 0.4, 0)]


def test_lines_on_screen_are_found_once_until_something_changes(sheet, monkeypatch):
    asked = []
    monkeypatch.setattr(
        flow_on_screen,
        "shown_lines",
        lambda *given: asked.append(given) or shown_lines(*given),
    )
    mirror(sheet, True, False, False)
    add_line(sheet, across((0.2, 0.4, 0), (0.8, 0.4, 0)), REACH)
    for _ in range(2):
        assert len(lines_on_screen(sheet, seen(sheet))) == 2
    assert len(asked) == 1

    sheet.wf_create_retopology.mirror_at[0] = 0.1
    assert lines_on_screen(sheet, seen(sheet))[1].points[0, 0] == pytest.approx(0)

    sheet.data.vertices[0].co.z = 0.5
    sheet.data.update()
    lines_on_screen(sheet, seen(sheet))
    assert len(asked) == 3

    clear_lines(sheet)
    assert lines_on_screen(sheet, seen(sheet)) == ()
