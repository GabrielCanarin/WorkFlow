import bpy
import numpy
import pytest

import wf_create
from wf_create import heat_reader, state
from wf_create.core.heat import RELIEF_HEIGHTS
from wf_create.runtime.heat import Heat, Painting

pytestmark = pytest.mark.blender


@pytest.fixture
def flag(clean_scene, registered) -> bpy.types.Object:
    return add_flag("Flag")


@pytest.fixture
def painted(monkeypatch) -> list:
    # Stands in for the background Blender: every place is as hot as the number of the reading.
    tasks = []

    def paint(task, _cancelled) -> Painting:
        tasks.append(task)
        levels = numpy.full((len(task.places), len(RELIEF_HEIGHTS)), float(len(tasks)))
        return Painting(task.known or Heat(task.points, task.triangles, levels), levels)

    monkeypatch.setattr(state, "paint", paint)
    return tasks


def add_flag(name: str) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(0, 0, 0), (2, 0, 0), (2, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    show(obj)
    return obj


def show(obj: bpy.types.Object) -> None:
    bpy.context.view_layer.update()
    for other in bpy.context.view_layer.objects:
        other.select_set(other == obj)
    bpy.context.view_layer.objects.active = obj
    bpy.context.view_layer.update()


def read() -> None:
    # What the timer does while the user looks at the mesh.
    while heat_reader.check() is not None:
        state.heat_job.join(10)
    if bpy.app.timers.is_registered(heat_reader.check):
        bpy.app.timers.unregister(heat_reader.check)


def shown_levels(obj: bpy.types.Object) -> numpy.ndarray | None:
    shown = heat_reader.shown(heat_reader.mesh_key(obj, obj.data))
    return None if shown is None else shown.levels


def test_levels_ask_for_the_map_and_keep_it(flag, painted):
    assert shown_levels(flag) is None
    assert bpy.app.timers.is_registered(heat_reader.check)

    read()
    read()

    assert shown_levels(flag).shape == (4, len(RELIEF_HEIGHTS))
    assert len(painted) == 1


def test_check_reads_a_mesh_that_changed_again(flag, painted):
    read()

    flag.data.vertices[0].co.x = 0.5
    flag.data.update()
    bpy.context.view_layer.update()
    read()

    assert len(painted) == 2


@pytest.mark.parametrize(("scale", "readings"), [((3, 3, 3), 1), ((3, 1, 1), 2)])
def test_check_reads_a_stretched_mesh_again(flag, painted, scale, readings):
    read()

    flag.scale = scale
    bpy.context.view_layer.update()
    read()

    assert len(painted) == readings


def test_known_surface_is_kept_for_the_same_mesh_and_purpose(flag):
    key = heat_reader.mesh_key(flag, flag.data)
    surface = object()

    heat_reader.keep_surface(key, (12_000, (), 0.5), surface)

    assert heat_reader.known_surface(key, (12_000, (), 0.5)) is surface
    assert heat_reader.known_surface(key, (6_000, (), 0.5)) is None
    assert heat_reader.known_surface(key, (12_000, (), 1.0)) is None
    heat_reader.forget(flag)
    assert heat_reader.known_surface(key, (12_000, (), 0.5)) is None


def test_check_paints_the_quads_with_the_map_of_their_original(flag, painted):
    read()
    quads = add_flag("Quads")
    quads.wf_create_retopology.source = flag
    show(quads)

    read()

    assert painted[1].known is not None
    # In the space of the engine: centred and one unit large.
    assert painted[1].places == pytest.approx(
        numpy.array([(-0.5, -0.25, 0), (0.5, -0.25, 0), (0.5, 0.25, 0), (-0.5, 0.25, 0)])
    )
    assert painted[1].facing == pytest.approx(numpy.array([(0, 0, 1)] * 4))
    assert shown_levels(quads)[0, 0] == 2


@pytest.mark.parametrize("scale", [(2, 1, 1), (-1, 1, 1)])
def test_check_faces_the_places_like_the_scaled_object(flag, painted, scale):
    flag.scale = scale
    bpy.context.view_layer.update()

    read()

    corners = painted[0].points[painted[0].triangles[0]]
    outward = numpy.cross(corners[1] - corners[0], corners[2] - corners[0])
    assert painted[0].places == pytest.approx(painted[0].points)
    assert painted[0].facing[0] == pytest.approx(outward / numpy.linalg.norm(outward))


def test_known_heat_is_the_map_the_screen_shows(flag, painted):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    assert heat_reader.known_heat(flag, depsgraph) is None

    read()

    assert len(heat_reader.known_heat(flag, depsgraph).points) == 4


def test_check_does_not_insist_on_a_mesh_it_cannot_read(flag, monkeypatch):
    def fail(_task, _cancelled) -> None:
        raise RuntimeError("broken")

    monkeypatch.setattr(state, "paint", fail)

    read()

    assert not heat_reader.reading()
    assert heat_reader.has_failed(heat_reader.mesh_key(flag, flag.data))
    assert shown_levels(flag) is None
    assert not bpy.app.timers.is_registered(heat_reader.check)


def test_forget_reads_an_edited_mesh_again(flag, painted):
    read()

    heat_reader.forget(flag)
    read()

    assert len(painted) == 2


def test_check_without_a_mesh_reads_nothing(flag, painted):
    flag.select_set(False)

    read()

    assert not painted


def test_the_maps_go_away_with_the_add_on(flag, painted):
    read()
    key = heat_reader.mesh_key(flag, flag.data)
    heat_reader.shown((0, 0, (), ()))

    heat_reader.unregister()

    assert not bpy.app.timers.is_registered(heat_reader.check)
    assert heat_reader.shown(key) is None


def test_unregister_while_a_map_is_read_stops_it(clean_scene, monkeypatch):
    wf_create.register()
    try:
        add_flag("Flag")
        stopped = []

        def wait(_task, cancelled) -> None:
            while not cancelled():
                pass
            stopped.append(True)

        monkeypatch.setattr(state, "paint", wait)
        assert heat_reader.check() is not None
    finally:
        wf_create.unregister()

    assert stopped == [True]


def test_paint_of_follows_the_stroke_until_it_ends(flag):
    key = heat_reader.mesh_key(flag, flag.data)
    before = heat_reader.paint_stamp(key, 3)
    stroke = numpy.ones((4, 2))

    heat_reader.show_stroke(key, stroke)

    assert heat_reader.paint_of(key, flag.data) is stroke
    assert heat_reader.paint_stamp(key, 3) != before
    heat_reader.end_stroke()
    assert not heat_reader.paint_of(key, flag.data).any()
    assert heat_reader.paint_stamp(key, 3) == before


def test_check_drops_a_map_of_a_mesh_edited_while_it_was_read(flag, painted):
    heat_reader.check()
    heat_reader.forget(flag)
    state.heat_job.join(10)

    heat_reader.check()

    assert shown_levels(flag) is None


def test_mesh_key_of_a_mesh_without_vertices(flag):
    flag.data.clear_geometry()

    assert heat_reader.mesh_key(flag, flag.data)[2] == 0
