import math
from types import SimpleNamespace

import bmesh
import bpy
import pytest
from mathutils import Matrix
from test_paint_heat import looking_at

from wf_create import flow_pen, state
from wf_create.flow_pen import Pen, sight
from wf_create.on_screen import brush_in_hand, pen_in_hand
from wf_create.services.flow_lines import read_lines

pytestmark = [pytest.mark.blender, pytest.mark.usefixtures("clean_scene", "registered")]


@pytest.fixture
def view():
    settings = bpy.context.window_manager.wf_create
    settings.retopology_tab = "FLOW"
    yield settings
    for name in ("retopology_tab", "flow_pen", "show_lines"):
        settings.property_unset(name)
    flow_pen.put_away()


@pytest.fixture
def sheet() -> bpy.types.Object:
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=20, y_subdivisions=20, size=1)
    return bpy.context.object


@pytest.fixture
def above(sheet) -> SimpleNamespace:
    # A view straight down on two units of the scene, 1000 pixels wide: the sheet goes from 250
    # to 750.
    return SimpleNamespace(
        selected_objects=[sheet],
        evaluated_depsgraph_get=bpy.context.evaluated_depsgraph_get,
        preferences=SimpleNamespace(system=SimpleNamespace(ui_scale=1.0)),
        region=SimpleNamespace(width=1000, height=1000),
        region_data=SimpleNamespace(
            is_perspective=False,
            view_perspective="ORTHO",
            view_matrix=Matrix.Translation((0, 0, -5)),
            view_distance=5.0,
            perspective_matrix=Matrix.Diagonal((1, 1, -0.1, 1)),
        ),
    )


def draw(context: SimpleNamespace, *mouse: tuple[float, float]) -> bool:
    pen = Pen(context)
    assert pen.start(context, mouse[0])
    for place in mouse[1:]:
        pen.draw(context, place)
    return pen.finish(context, mouse[-1])


def test_drawing_leaves_a_line_up_to_the_mouse(sheet, above, view):
    assert draw(above, (300, 500), (400, 500), (600, 500))

    (line,) = read_lines(sheet)
    assert line.points[0] == pytest.approx((-0.4, 0, 0), abs=0.01)
    assert line.points[-1] == pytest.approx((0.2, 0, 0), abs=0.01)


def test_drawing_back_to_the_start_closes_the_ring(sheet, above, view):
    turns = [math.tau * share / 40 for share in range(41)]

    draw(above, *((500 + 150 * math.cos(turn), 500 + 150 * math.sin(turn)) for turn in turns))

    assert [line.closed for line in read_lines(sheet)] == [True]


def test_drawing_may_start_just_beside_the_mesh(sheet, above, view):
    assert draw(above, (230, 500), (400, 500))

    assert read_lines(sheet)[0].points[0, 0] == pytest.approx(-0.5, abs=0.01)


def test_drawing_across_a_gap_leaves_a_line_on_each_side(sheet, above, view):
    # Blender crashed here: the first line frees the mesh that the second one was read from.
    mesh = sheet.data
    edit = bmesh.new()
    edit.from_mesh(mesh)
    middle = [face for face in edit.faces if abs(face.calc_center_median().x) < 0.1]
    bmesh.ops.delete(edit, geom=middle, context="FACES")
    edit.to_mesh(mesh)
    edit.free()

    assert draw(above, (300, 500), (700, 500))

    ends = sorted(tuple(line.points[[0, -1], 0]) for line in read_lines(sheet))
    assert ends == [pytest.approx((-0.4, -0.1), abs=0.02), pytest.approx((0.1, 0.4), abs=0.02)]


def test_a_line_that_goes_a_little_past_another_ends_on_it(sheet, above, view):
    draw(above, (300, 500), (700, 500))

    draw(above, (500, 300), (500, 400), (500, 514))

    end = read_lines(sheet)[1].points[-1]
    assert end == pytest.approx((0, 0, 0), abs=0.002)


def test_a_line_that_stops_just_before_another_reaches_it(sheet, above, view):
    draw(above, (300, 500), (700, 500))

    draw(above, (500, 300), (500, 400), (500, 485))

    assert read_lines(sheet)[1].points[-1] == pytest.approx((0, 0, 0), abs=0.002)


def test_a_line_that_starts_beside_another_starts_on_it(sheet, above, view):
    draw(above, (300, 500), (700, 500))

    draw(above, (500, 515), (500, 700))

    assert read_lines(sheet)[1].points[0] == pytest.approx((0, 0, 0), abs=0.002)


def test_a_line_that_goes_on_crosses_the_other(sheet, above, view):
    draw(above, (300, 500), (700, 500))

    draw(above, (500, 300), (500, 700))

    assert read_lines(sheet)[1].points[-1, 1] == pytest.approx(0.4, abs=0.01)


def test_the_end_of_a_line_is_chosen_before_its_side(sheet, above, view):
    draw(above, (300, 500), (600, 500))

    draw(above, (610, 510), (610, 700))

    assert len(read_lines(sheet)) == 1


def test_a_line_that_goes_a_little_past_the_mirror_ends_on_it(sheet, above, view):
    sheet.wf_create_retopology.mirror = (True, False, False)

    draw(above, (700, 600), (600, 600), (488, 600))

    ends = read_lines(sheet)[0].points[[0, -1], 0]
    assert ends == pytest.approx((0.4, 0), abs=0.002)


def test_the_pen_shows_where_the_line_will_meet_another(sheet, above, view):
    draw(above, (300, 500), (700, 500))
    pen = Pen(above)

    pen.aim(above, (500, 510), erasing=False)
    assert sight().landing == pytest.approx((0, 0, 0), abs=0.002)

    pen.aim(above, (500, 560), erasing=False)
    assert sight().landing is None


def test_drawing_far_from_the_mesh_does_not_start(above, view):
    assert not Pen(above).start(above, (100, 500))


def test_a_click_leaves_no_line(sheet, above, view):
    assert not draw(above, (500, 500), (502, 500))

    assert read_lines(sheet) == []


def test_drawing_shows_what_was_drawn_so_far(above, view):
    pen = Pen(above)
    pen.start(above, (300, 500))

    pen.draw(above, (500, 500))

    assert sight().mouse == (500, 500)
    assert sight().pen[0] < 500
    assert len(sight().drawn[0]) > 10


def test_aim_with_shift_chooses_the_line_under_the_mouse(above, view):
    draw(above, (300, 500), (600, 500))
    pen = Pen(above)

    pen.aim(above, (400, 505), erasing=True)
    assert sight().chosen == 0

    pen.aim(above, (400, 700), erasing=True)
    assert sight().chosen is None


def test_erase_takes_the_line_under_the_mouse_and_goes_on(sheet, above, view):
    draw(above, (300, 400), (600, 400))
    draw(above, (300, 600), (600, 600))
    pen = Pen(above)

    assert not pen.erase(above, (400, 500))
    assert pen.erase(above, (400, 400))
    assert pen.erase(above, (400, 600))

    assert read_lines(sheet) == []


def test_pen_is_in_hand_as_soon_as_the_tab_opens(view):
    assert pen_in_hand(looking_at())

    view.retopology_tab = "HEAT"

    assert not pen_in_hand(looking_at())


def test_pen_and_brush_are_never_in_hand_together(view):
    view.heat_brush = "PAINT"

    assert brush_in_hand(looking_at()).name == "NONE"

    view.property_unset("heat_brush")


@pytest.mark.parametrize("name", ["flow_pen", "show_lines"])
def test_pen_is_put_aside_when_it_is_off_or_the_lines_are_hidden(view, name):
    setattr(view, name, False)

    assert not pen_in_hand(looking_at())


@pytest.mark.parametrize("away", [{"mode": "SCULPT"}, {"tab": "Item"}, {"meshes": 2}])
def test_pen_is_put_aside_where_there_is_nothing_to_draw_on(view, away):
    assert not pen_in_hand(looking_at(**away))


def test_pen_is_put_aside_while_the_quads_are_made(view, monkeypatch):
    monkeypatch.setattr(state, "retopology_running", lambda: True)

    assert not pen_in_hand(looking_at())


def test_erase_flow_lines_takes_them_all(sheet, above, view):
    assert not bpy.ops.wf_create.erase_flow_lines.poll()
    draw(above, (300, 500), (600, 500))

    assert bpy.ops.wf_create.erase_flow_lines() == {"FINISHED"}

    assert read_lines(sheet) == []


@pytest.mark.parametrize("action", ["aim_flow_pen", "draw_flow_line"])
def test_pen_shortcuts_are_off_outside_the_view(view, action):
    assert not getattr(bpy.ops.wf_create, action).poll()
