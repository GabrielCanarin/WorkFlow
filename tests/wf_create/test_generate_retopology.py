import time

import bpy
import numpy
import pytest
from mathutils import Matrix
from quad_doubles import QUAD, RESULT, TRACED, steps

from wf_create import completion, heat_reader, sides_check, state
from wf_create.operators import quads
from wf_create.runtime import reflow
from wf_create.runtime.jobs import JobState, Outcome
from wf_create.runtime.retopology import Quads
from wf_create.selection import selected_source, shown_mesh
from wf_create.services.flow_cuts import add_cuts
from wf_create.services.flow_lines import add_line
from wf_create.services.heat_paint import read_paint, write_paint
from wf_create.services.polylines import Line, point_tree, reflected
from wf_create.services.retopology import (
    measure_sides,
    mirror_planes,
    own_results,
    read_surface,
)

pytestmark = pytest.mark.blender

WORKS = steps(trace=TRACED, place=f"{QUAD} > {RESULT}")


@pytest.fixture
def scene(clean_scene, registered) -> bpy.types.Scene:
    return clean_scene


@pytest.fixture
def script(scripted_engine, monkeypatch):
    # The path that follows the lines of the shape has tests of its own, with the real engine.
    monkeypatch.setattr(reflow, "can_reflow", lambda _: False)

    def use(text: str) -> None:
        monkeypatch.setattr(state, "RETOPOLOGY_ENGINE", scripted_engine(text).files)

    return use


SQUARE = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0))
# No upright mirror fits it.
SLANTED = ((0, 0, 0), (3, 0, 0), (4, 1, 0), (1, 1, 0))


def add_mesh(name: str, corners: tuple = SQUARE) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(corners, [], [(0, 1, 2, 3)])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    return obj


def add_whole_mesh(name: str) -> bpy.types.Object:
    # As if the user had turned every mirror off, on a shape without two sides alike.
    obj = add_mesh(name, SLANTED)
    measure_sides(obj, read_surface(obj, bpy.context.evaluated_depsgraph_get()))
    obj.wf_create_retopology.mirror = (False, False, False)
    return obj


def select(*objects: bpy.types.Object) -> None:
    for obj in bpy.context.view_layer.objects:
        obj.select_set(obj in objects)
    bpy.context.view_layer.objects.active = objects[-1]


def generate() -> None:
    assert bpy.ops.wf_create.generate_retopology() == {"FINISHED"}
    state.job.join(30)
    completion.poll()


def until_cancelled(_report, cancelled) -> None:
    while not cancelled():
        time.sleep(0.01)


def names() -> set[str]:
    return {obj.name for obj in bpy.data.objects}


def test_generate_retopology_adds_the_quads_and_hides_the_original(scene, script):
    script(WORKS)
    flag = add_whole_mesh("Flag")
    select(flag)

    generate()

    result = flag.wf_create_retopology.result
    assert state.job.snapshot().outcome is Outcome.DONE
    assert names() == {"Flag", "Flag Retopology"}
    assert [len(face.vertices) for face in result.data.polygons] == [4]
    assert flag.hide_get()
    assert not result.hide_get()
    assert bpy.context.selected_objects == [result]
    assert bpy.context.view_layer.objects.active == result
    assert len(flag.data.polygons) == 1


def test_generate_retopology_from_the_result_starts_over_from_the_original(scene, script):
    script(WORKS)
    flag = add_mesh("Flag")
    select(flag)
    generate()

    generate()

    assert names() == {"Flag", "Flag Retopology"}
    assert flag.wf_create_retopology.result.wf_create_retopology.source == flag
    assert len(bpy.data.meshes) == 2


def test_generate_retopology_asks_for_the_quads_of_the_selected_mesh(scene, script, tmp_path):
    asked = tmp_path / "asked"
    script(
        steps(
            trace=TRACED,
            place=f"echo $WF_TARGET_QUADS > {asked}; {QUAD} > {RESULT}",
        )
    )
    flag = add_whole_mesh("Flag")
    # More than the engine starts with anyway.
    flag.wf_create_retopology.auto_quads = False
    flag.wf_create_retopology.quads = 30_000
    select(flag)

    generate()

    # No detail is smaller than these, so the engine starts with no more.
    assert asked.read_text().strip() == "30000"


def test_generate_retopology_with_several_meshes_selected_refuses(scene):
    select(add_mesh("Flag"), add_mesh("Mast"))

    with pytest.raises(RuntimeError, match="2 meshes are selected"):
        bpy.ops.wf_create.generate_retopology()

    assert not state.job_running()
    assert names() == {"Flag", "Mast"}


def test_generate_retopology_without_a_mesh_selected_refuses(scene):
    add_mesh("Flag")

    with pytest.raises(RuntimeError, match="Select a mesh first"):
        bpy.ops.wf_create.generate_retopology()


def test_generate_retopology_while_a_job_runs_refuses(scene):
    select(add_mesh("Flag"))
    state.job.start(until_cancelled)

    with pytest.raises(RuntimeError, match="already running"):
        bpy.ops.wf_create.generate_retopology()

    state.job.cancel()
    state.job.join(5)


def test_generate_retopology_that_fails_changes_nothing_and_says_why(scene, script):
    script("echo broken surface; exit 3")
    flag = add_mesh("Flag")
    select(flag)

    generate()

    assert "broken surface" in state.job.snapshot().error
    assert names() == {"Flag"}
    assert not flag.hide_get()


def test_cancel_retopology_changes_nothing(scene, script):
    script("sleep 30")
    flag = add_mesh("Flag")
    select(flag)
    bpy.ops.wf_create.generate_retopology()

    assert bpy.ops.wf_create.cancel_retopology() == {"FINISHED"}
    state.job.join(10)
    completion.poll()

    assert state.job.snapshot().outcome is Outcome.CANCELLED
    assert names() == {"Flag"}
    assert not flag.hide_get()


def test_cancel_retopology_does_not_offer_to_stop_another_job(scene):
    state.job.start(until_cancelled)

    assert not bpy.ops.wf_create.cancel_retopology.poll()

    state.job.cancel()
    state.job.join(5)


def test_generate_retopology_of_a_mesh_deleted_meanwhile_adds_nothing(scene, script):
    script(WORKS)
    flag = add_mesh("Flag")
    select(flag)
    bpy.ops.wf_create.generate_retopology()
    bpy.data.objects.remove(flag)

    state.job.join(30)
    completion.poll()

    assert names() == set()


def test_generate_retopology_follows_a_mesh_renamed_meanwhile(scene, script):
    script(WORKS)
    flag = add_mesh("Flag")
    select(flag)
    bpy.ops.wf_create.generate_retopology()
    flag.name = "Banner"

    state.job.join(30)
    completion.poll()

    assert names() == {"Banner", "Banner Retopology"}


def test_generate_retopology_leaves_edit_mode_before_replacing(scene, script):
    script(WORKS)
    flag = add_mesh("Flag")
    select(flag)
    generate()
    bpy.ops.wf_create.generate_retopology()
    bpy.ops.object.mode_set(mode="EDIT")

    state.job.join(30)
    completion.poll()

    assert bpy.context.mode == "OBJECT"
    assert names() == {"Flag", "Flag Retopology"}


def test_generate_retopology_is_off_outside_object_mode(scene):
    select(add_mesh("Flag"))
    bpy.ops.object.mode_set(mode="EDIT")

    assert not bpy.ops.wf_create.generate_retopology.poll()


def test_generate_retopology_compares_the_sides_of_a_mesh_nobody_looked_at(scene, script, tmp_path):
    asked = tmp_path / "asked"
    script(
        steps(
            trace=TRACED,
            place=f"echo $WF_TARGET_QUADS >> {asked}; {QUAD} > {RESULT}",
        )
    )
    flag = add_mesh("Flag")
    select(flag)

    generate()

    assert list(flag.wf_create_retopology.mirror) == [True, True, False]
    # Several numbers are tried, all for one of the four parts alike.
    assert set(asked.read_text().split()) == {"275", "300", "325", "350"}


def test_check_compares_the_sides_of_the_selected_mesh(scene):
    flag = add_mesh("Flag")
    select(flag)

    sides_check.check()

    assert flag.wf_create_retopology.measured_faces == 1
    assert list(flag.wf_create_retopology.mirror_at) == pytest.approx([0.5, 0.5, 0], abs=1e-3)


def test_check_without_a_mesh_changes_nothing(scene):
    flag = add_mesh("Flag")

    sides_check.check()

    assert not flag.wf_create_retopology.measured_faces


def test_pending_asks_for_a_measure_once_and_forgets_it_when_the_add_on_goes(scene):
    flag = add_mesh("Flag")

    assert sides_check.pending(flag)
    assert bpy.app.timers.is_registered(sides_check.check)
    sides_check.unregister()
    assert not bpy.app.timers.is_registered(sides_check.check)

    select(flag)
    sides_check.check()
    assert not sides_check.pending(flag)


def test_generate_retopology_again_still_counts_the_modifiers_of_the_hidden_original(
    scene, script, monkeypatch
):
    script(WORKS)
    flag = add_whole_mesh("Flag")
    flag.modifiers.new("array", "ARRAY").count = 3
    select(flag)
    generate()
    given = []
    start = state.start_retopology
    monkeypatch.setattr(
        state, "start_retopology", lambda *task, **how: given.append(task) or start(*task, **how)
    )

    generate()

    assert len(given[0][1]) == 6


def test_generate_retopology_passes_the_sliders_and_the_map_on_screen(scene, script, monkeypatch):
    script(WORKS)
    flag = add_whole_mesh("Flag")
    flag.wf_create_retopology.detail = 80
    flag.wf_create_retopology.relief = 25
    flag.wf_create_retopology.smooth = 100
    select(flag)
    heat, surface = object(), object()
    given = {}
    monkeypatch.setattr(heat_reader, "known_heat", lambda *_: heat)
    monkeypatch.setattr(heat_reader, "known_surface", lambda *_: surface)
    monkeypatch.setattr(
        state, "start_retopology", lambda *_, **how: given.update(how) or state.Run()
    )

    bpy.ops.wf_create.generate_retopology()

    assert given == {
        "detail": pytest.approx(0.8),
        "relief": 0.25,
        "smooth": 1.0,
        "heat": heat,
        "prepared": surface,
        "strokes": None,
        "drawing": None,
        "cuts": None,
        "tag": state.RETOPOLOGY,
    }


def test_generate_retopology_passes_the_lines_drawn_over_the_mesh(scene, script, monkeypatch):
    script(WORKS)
    flag = add_whole_mesh("Flag")
    add_line(flag, Line(numpy.array([[0.1, 0.1, 0], [0.4, 0.1, 0], [0.8, 0.1, 0]])), 0.01)
    select(flag)
    given = {}
    monkeypatch.setattr(
        state, "start_retopology", lambda *_, **how: given.update(how) or state.Run()
    )

    bpy.ops.wf_create.generate_retopology()

    assert given["drawing"].ends.tolist() == [3]
    assert given["drawing"].closed.tolist() == [False]


def test_generate_retopology_passes_the_cuts_apart_from_the_lines(scene, script, monkeypatch):
    script(WORKS)
    flag = add_whole_mesh("Flag")
    cut = Line(numpy.array([[1.0, -1, 0], [1.0, 0.5, 0], [1.0, 2, 0]]))
    add_cuts(flag, [[cut]], cut.points[0])
    select(flag)
    given = {}
    monkeypatch.setattr(
        state, "start_retopology", lambda *_, **how: given.update(how) or state.Run()
    )

    bpy.ops.wf_create.generate_retopology()

    assert given["cuts"].lines.ends.tolist() == [3]
    assert given["cuts"].kinds.tolist() == [[False, False, False]]
    assert given["drawing"] is None


def test_generate_retopology_of_a_cut_mesh_has_both_sides_of_every_mirror(
    scene, script, monkeypatch
):
    # The quads of parts are made alike on the sides of the first one alone.
    script(WORKS)
    flag = add_mesh("Flag", SLANTED)
    settings = flag.wf_create_retopology
    measure_sides(flag, read_surface(flag, bpy.context.evaluated_depsgraph_get()))
    settings.mirror = (True, True, False)
    write_paint(flag.data, numpy.ones((4, 2)))
    cut = Line(numpy.array([[1.0, -1, 0], [1.0, 0.5, 0], [1.0, 2, 0]]))
    add_cuts(flag, [[cut]], cut.points[0])
    select(flag)
    given = []
    monkeypatch.setattr(
        state, "start_retopology", lambda *what, **how: given.append((what, how)) or state.Run()
    )

    bpy.ops.wf_create.generate_retopology()

    (((points, triangles, _, planes), how),) = given
    assert [plane.axis for plane in planes] == [0]
    to_local = read_surface(flag, bpy.context.evaluated_depsgraph_get()).to_local
    image = reflected(points, mirror_planes(flag, to_local)[1])
    assert point_tree(points).nearest(image)[1].max() < 1e-6
    assert len(numpy.unique(triangles)) == len(points)
    assert len(how["strokes"].places) == len(how["strokes"].paint) == 4


def finished_in_two(source: bpy.types.Object) -> list[bpy.types.Object]:
    # As when a run of a mesh that was cut ends: two quads side by side, each a part.
    points = numpy.array([(x, y, 0) for x in (0, 1, 2) for y in (0, 1)], dtype=float)
    faces = numpy.array([(0, 2, 3, 1), (2, 4, 5, 3)])
    run = state.Run()
    run.result = Quads(points, faces, None, None, numpy.array([0, 1]))
    given = source.session_uid, Matrix(), run, None, None, None
    quads.finish_quads(quads.Pending(*given), JobState(outcome=Outcome.DONE))
    return own_results(source)


def test_finish_quads_of_parts_adds_and_selects_a_mesh_for_each(scene):
    flag = add_mesh("Flag")
    select(flag)

    parts = finished_in_two(flag)

    assert names() == {"Flag", "Flag Part 1", "Flag Part 2"}
    assert set(bpy.context.selected_objects) == set(parts)
    assert bpy.context.view_layer.objects.active == parts[0]
    assert flag.hide_get()


def test_the_parts_of_a_mesh_stand_for_it_together(scene):
    flag, other = add_mesh("Flag"), add_mesh("Other")
    select(flag)
    parts = finished_in_two(flag)

    assert selected_source(bpy.context) == flag
    assert shown_mesh(bpy.context) == flag
    select(parts[1])
    assert selected_source(bpy.context) == flag

    select(parts[0], other)

    with pytest.raises(ValueError, match="2 meshes are selected"):
        selected_source(bpy.context)


def test_generate_retopology_marks_the_hard_edges_asked_for(scene, script, monkeypatch):
    script(WORKS)
    flag = add_whole_mesh("Flag")
    flag.wf_create_retopology.hard_edges = True
    flag.wf_create_retopology.hard_angle = 1
    select(flag)
    asked = []
    monkeypatch.setattr(quads, "mark_hard_edges", lambda mesh, angle: asked.append((mesh, angle)))

    assert bpy.ops.wf_create.generate_retopology() == {"FINISHED"}
    flag.wf_create_retopology.hard_edges = False
    state.job.join(30)
    completion.poll()

    result = flag.wf_create_retopology.result
    assert asked == [(result.data, 1)]


def test_generate_retopology_leaves_the_paint_on_the_quads(scene, script):
    script(WORKS)
    flag = add_whole_mesh("Flag")
    write_paint(flag.data, numpy.ones((4, 2)))
    select(flag)

    generate()

    quads = flag.wf_create_retopology.result
    assert read_paint(quads.data) == pytest.approx(numpy.ones((len(quads.data.vertices), 2)))
