import time
from unittest.mock import ANY

import bpy
import numpy
import pytest
from quad_doubles import QUAD, RESULT, TRACED, steps

from wf_create import completion, heat_reader, sides_check, state
from wf_create.core.tuning import Tuning
from wf_create.operators import generate_retopology
from wf_create.runtime.jobs import Outcome
from wf_create.services.flow_lines import add_line
from wf_create.services.heat_paint import read_paint, write_paint
from wf_create.services.polylines import Line
from wf_create.services.retopology import measure_sides, read_surface
from wf_create.services.saved_lines import Kind, store_lines

pytestmark = pytest.mark.blender

WORKS = steps(trace=TRACED, place=f"{QUAD} > {RESULT}")


@pytest.fixture
def scene(clean_scene, registered) -> bpy.types.Scene:
    return clean_scene


@pytest.fixture
def script(scripted_engine, monkeypatch):
    def use(text: str) -> None:
        monkeypatch.setattr(state, "RETOPOLOGY_ENGINE", scripted_engine(text).files)

    return use


def add_mesh(name: str) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    return obj


def add_whole_mesh(name: str) -> bpy.types.Object:
    # As if the user had turned every mirror off.
    obj = add_mesh(name)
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
    flag.wf_create_retopology.quads = 3_000
    select(flag)

    generate()

    assert asked.read_text().strip() == "3000"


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
            place=f"echo $WF_TARGET_QUADS > {asked}; {QUAD} > {RESULT}",
        )
    )
    flag = add_mesh("Flag")
    select(flag)

    generate()

    assert list(flag.wf_create_retopology.mirror) == [True, True, False]
    assert asked.read_text().strip() == "3000"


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
    flag.wf_create_retopology.holes = 75
    flag.wf_create_retopology.smooth = 100
    select(flag)
    heat, shape = object(), object()
    given = {}
    monkeypatch.setattr(heat_reader, "known_heat", lambda *_: heat)
    monkeypatch.setattr(heat_reader, "known_shape", lambda *_: shape)
    monkeypatch.setattr(
        state, "start_retopology", lambda *_, **how: given.update(how) or state.Run()
    )

    bpy.ops.wf_create.generate_retopology()

    assert given == {
        "tuning": Tuning(holes=0.75, smooth=1.0),
        "detail": pytest.approx(0.8),
        "relief": 0.25,
        "heat": heat,
        "shape": shape,
        "strokes": None,
        "drawn": ANY,
        "erased": ANY,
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

    assert given["drawn"].ends.tolist() == [3]
    assert given["drawn"].closed.tolist() == [False]
    assert given["erased"].each() == []


def test_generate_retopology_passes_the_erased_creases(scene, script, monkeypatch):
    script(WORKS)
    flag = add_whole_mesh("Flag")
    crease = Line(numpy.array([[0.1, 0.1, 0], [0.8, 0.1, 0]]))
    store_lines(flag, [crease], Kind.ERASED)
    select(flag)
    given = {}
    monkeypatch.setattr(
        state, "start_retopology", lambda *_, **how: given.update(how) or state.Run()
    )

    bpy.ops.wf_create.generate_retopology()

    assert given["erased"].ends.tolist() == [2]
    assert given["drawn"].each() == []


def test_generate_retopology_marks_the_hard_edges_asked_for(scene, script, monkeypatch):
    script(WORKS)
    flag = add_whole_mesh("Flag")
    flag.wf_create_retopology.hard_edges = True
    flag.wf_create_retopology.hard_angle = 1
    select(flag)
    asked = []
    monkeypatch.setattr(
        generate_retopology, "mark_hard_edges", lambda mesh, angle: asked.append((mesh, angle))
    )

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
