from types import SimpleNamespace

import bpy
import numpy
import pytest

import wf_create
from wf_create import completion, crease_reader, heat_reader, state
from wf_create.core.quads import TriangleMesh
from wf_create.runtime.retopology import Lines, Shape
from wf_create.services.retopology import measure_sides, read_surface

pytestmark = pytest.mark.blender

LOW = numpy.array([(0.1, 0, 0), (0.5, 0, 0)])
HIGH = numpy.array([(0.1, 0.2, 0), (0.5, 0.2, 0)])
SHAPE = Shape(
    TriangleMesh(((0, 0, 0), (1, 0, 0), (0, 1, 0)), ((0, 1, 2),)),
    Lines.of([(LOW, False), (HIGH, False)]),
    0.05,
)


@pytest.fixture
def flag(clean_scene, registered) -> bpy.types.Object:
    mesh = bpy.data.meshes.new("Flag")
    mesh.from_pydata([(0, 0, 0), (2, 0, 0), (2, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    obj = bpy.data.objects.new("Flag", mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.context.view_layer.update()
    measure_sides(obj, read_surface(obj, bpy.context.evaluated_depsgraph_get()))
    obj.wf_create_retopology.mirror = (False, False, False)
    return obj


@pytest.fixture
def tasks(monkeypatch) -> list:
    # Stands in for the background Blender.
    found = []

    def find(task, _report, _cancelled) -> Shape:
        found.append(task)
        return SHAPE

    monkeypatch.setattr(state, "find_shape", find)
    return found


def read(obj: bpy.types.Object) -> None:
    # What the view and the timer do while the user looks at the mesh.
    creases(obj)
    while crease_reader.check() is not None:
        state.crease_job.join(10)
    if bpy.app.timers.is_registered(crease_reader.check):
        bpy.app.timers.unregister(crease_reader.check)


def creases(obj: bpy.types.Object) -> list | None:
    return crease_reader.creases(obj, bpy.context.evaluated_depsgraph_get())


def toggle(obj: bpy.types.Object, number: int) -> None:
    crease_reader.toggle(obj, bpy.context.evaluated_depsgraph_get(), number)


def test_creases_are_asked_for_once(flag, tasks):
    assert creases(flag) is None
    assert bpy.app.timers.is_registered(crease_reader.check)

    read(flag)
    read(flag)

    assert [crease.erased for crease in creases(flag)] == [False, False]
    assert len(tasks) == 1


def test_toggle_erases_a_crease_with_its_reflection_and_brings_it_back(flag, tasks):
    flag.wf_create_retopology.mirror = (True, False, False)
    read(flag)

    toggle(flag, 1)
    assert {crease.number for crease in creases(flag) if crease.erased} == {1}
    assert sum(crease.erased for crease in creases(flag)) == 2

    toggle(flag, 1)
    assert not any(crease.erased for crease in creases(flag))
    assert not flag.wf_create_retopology.erased


def test_creases_come_and_go_with_the_slider_without_another_reading(flag, tasks):
    read(flag)
    toggle(flag, 1)

    flag.wf_create_retopology.creases = 50
    assert [crease.number for crease in creases(flag)] == [0]
    flag.wf_create_retopology.creases = 0
    assert creases(flag) == []
    flag.wf_create_retopology.creases = 100
    assert [crease.erased for crease in creases(flag)] == [False, True]
    assert len(tasks) == 1


def test_an_erased_crease_stays_erased_when_the_quads_change(flag, tasks):
    read(flag)
    toggle(flag, 0)

    flag.wf_create_retopology.quads = 3_000
    read(flag)

    assert [crease.erased for crease in creases(flag)] == [True, False]


def test_creases_are_in_the_space_of_the_mesh_with_their_reflections(flag, tasks):
    flag.wf_create_retopology.mirror = (True, False, False)

    read(flag)

    # The engine sees the flag centred and one unit large.
    here, _, there, _ = (crease.points for crease in creases(flag))
    assert here == pytest.approx(numpy.array([(1.2, 0.5, 0), (2, 0.5, 0)]))
    assert there == pytest.approx(numpy.array([(0.8, 0.5, 0), (0, 0.5, 0)]))


@pytest.mark.parametrize(("name", "value"), [("quads", 3_000), ("holes", 80)])
def test_check_reads_again_for_another_surface(flag, tasks, name, value):
    read(flag)

    setattr(flag.wf_create_retopology, name, value)
    assert creases(flag) is None
    read(flag)

    assert len(tasks) == 2


def test_check_waits_for_the_settings_to_settle(flag, tasks):
    for quads in (3_000, 4_000, 5_000):
        flag.wf_create_retopology.quads = quads
        creases(flag)
        assert crease_reader.check() is not None

    assert not tasks
    read(flag)
    assert [task.target_quads for task in tasks] == [5_000]


def test_check_reads_only_what_the_view_asked_for(flag, tasks):
    creases(flag)
    # The tab is closed by now, so nothing is drawn with the new number.
    flag.wf_create_retopology.quads = 3_000

    while crease_reader.check() is not None:
        state.crease_job.join(10)

    assert not tasks


def test_check_keeps_the_surface_for_the_next_retopology(flag, tasks):
    read(flag)

    depsgraph = bpy.context.evaluated_depsgraph_get()
    key = heat_reader.mesh_key(flag, flag.data)
    to_local = read_surface(flag, depsgraph).to_local
    assert heat_reader.known_shape(key, heat_reader.purpose_of(flag, to_local)) is SHAPE


def test_check_leaves_the_machine_to_the_quads(flag, tasks, monkeypatch):
    monkeypatch.setattr(state, "retopology_job", lambda: SimpleNamespace(running=True))
    monkeypatch.setattr(completion, "_follow_up", lambda _snapshot: None)

    read(flag)

    assert not tasks


def test_a_failed_reading_is_not_repeated(flag, monkeypatch):
    def fail(*_task) -> None:
        raise RuntimeError("No creases today")

    monkeypatch.setattr(state, "find_shape", fail)
    read(flag)

    assert creases(flag) is None
    assert crease_reader.has_failed(flag, bpy.context.evaluated_depsgraph_get())
    assert not bpy.app.timers.is_registered(crease_reader.check)


def test_unregister_forgets_the_creases(flag, tasks):
    creases(flag)

    wf_create.unregister()

    assert not bpy.app.timers.is_registered(crease_reader.check)
    wf_create.register()
