import threading

import bpy
import numpy
import pytest
from blend_builders import export_glb, save_image
from engine_doubles import FakeSession, install_fake_engine
from fake_comfy import PROMPT_ID, event
from mathutils import Matrix

from wf_create import completion, state
from wf_create.canvas.tree import ensure_canvas
from wf_create.core.texture_graph import ENGINE_MAPS, MapKind, TextureRequest, texture_graph
from wf_create.runtime.jobs import Outcome
from wf_create.runtime.texture_copy import CopiedMaps
from wf_create.services.retopology import place_quads
from wf_create.services.texture import earlier_maps, painted

pytestmark = pytest.mark.blender


@pytest.fixture
def canvas(registered, tmp_path):
    bpy.ops.wm.read_homefile(use_empty=True)
    tree = ensure_canvas(bpy.data)
    image = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeImage")
    texture = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeTexture")
    picture = save_image(tmp_path / "car.png", 16, 16, white_rows=range(4, 12))
    image.image_path = str(picture)
    return texture


@pytest.fixture
def target(canvas):
    bpy.ops.mesh.primitive_cube_add(size=2.0, location=(3.0, 0.0, 1.0))
    obj = bpy.context.active_object
    obj.data.uv_layers.remove(obj.data.uv_layers[0])
    obj.name = "Car"
    obj["wf_stage"] = "create"
    obj.data.materials.append(bpy.data.materials.new("Clay"))
    mesh_card = next(node for node in canvas.id_data.nodes if node.bl_idname == "WF_CreateNodeMesh")
    mesh_card.last_mesh = obj
    return obj


@pytest.fixture
def engine(registered, monkeypatch, fake_comfy):
    install_fake_engine(registered)
    session = FakeSession(port=fake_comfy.port)
    monkeypatch.setattr(state, "session", session)
    fake_comfy.output_root = state.engine_paths().output
    fake_comfy.output_root.mkdir(parents=True, exist_ok=True)
    return session


@pytest.fixture
def low(canvas, engine, target):
    # What a Retopology card between the 3D card and the Texture card made of the mesh.
    tree = canvas.id_data
    retopology = tree.nodes.new("WF_CreateNodeRetopology")
    tree.links.new(canvas.inputs[0].links[0].from_socket, retopology.inputs[0])
    tree.links.new(retopology.outputs[0], canvas.inputs[0])
    corners = numpy.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], dtype=float)
    return place_quads(target, corners, numpy.array([(0, 1, 2, 3)]), Matrix(), bpy.context.scene)


def serve_texture(fake_comfy, maps=ENGINE_MAPS, unwrap=True) -> None:
    request = TextureRequest(frozenset(maps), 1024, 1, "wf_create/run/", unwrap)
    graph = texture_graph(request)
    folder = fake_comfy.output_root / "wf_create" / "run"
    folder.mkdir(parents=True, exist_ok=True)
    export_glb(folder / "mesh_00001_.glb", [(0.0, 0.0, 0.0)])

    def saved(name: str) -> dict:
        return {"filename": name, "subfolder": "wf_create/run", "type": "output"}

    outputs = {}
    if graph.mesh_node is not None:
        outputs[graph.mesh_node] = {"3d": [saved("mesh_00001_.glb")]}
    for kind, node in graph.map_nodes.items():
        save_image(folder / f"{kind.value}.png", 8, 8)
        outputs[node] = {"images": [saved(f"{kind.value}.png")]}
    fake_comfy.script = [event("executing", node=None, prompt_id=PROMPT_ID)]
    fake_comfy.history_entry = {
        "outputs": outputs,
        "status": {"status_str": "success", "completed": True, "messages": []},
    }


def canvas_token(fake_comfy) -> str:
    # Each run uploads its mesh under its own token, so the engine never reuses a cached mesh.
    name = fake_comfy.uploads[0]["filename"]
    assert len(name) == len("0" * 32 + ".glb")
    return name.removesuffix(".glb")


def finish_job() -> None:
    state.job.join(10)
    completion.poll()


def test_generate_texture_needs_a_mesh_from_the_3d_card(canvas, engine):
    with pytest.raises(RuntimeError, match="Generate a mesh on the wired 3D card"):
        bpy.ops.wf_create.generate_texture(node_name=canvas.name)

    assert not state.job_running()


def test_generate_texture_needs_a_ticked_map(canvas, engine, target):
    canvas.map_color = canvas.map_metal = canvas.map_roughness = canvas.map_ao = False

    with pytest.raises(RuntimeError, match="at least one map"):
        bpy.ops.wf_create.generate_texture(node_name=canvas.name)

    assert not state.job_running()


def test_generate_texture_paints_the_selected_mesh(canvas, engine, fake_comfy, target):
    serve_texture(fake_comfy)
    old_mesh = target.data.name

    result = bpy.ops.wf_create.generate_texture(node_name=canvas.name)
    finish_job()

    assert result == {"FINISHED"}
    assert state.job.snapshot().outcome is Outcome.DONE
    assert canvas.error == ""
    assert bpy.data.objects.get("Car") == target
    assert target.data.name == old_mesh
    assert tuple(target.location) == pytest.approx((3.0, 0.0, 1.0))
    assert [material.name for material in target.data.materials] == ["M_Car"]
    assert {image.name for image in bpy.data.images} == {
        "T_Car_BaseColor.png",
        "T_Car_Metallic.png",
        "T_Car_Roughness.png",
        "T_Car_AO.png",
    }
    assert len(bpy.data.objects) == 1
    uploads = [upload["filename"] for upload in fake_comfy.uploads]
    assert uploads == [f"{canvas_token(fake_comfy)}.glb", "car.png"]


def test_generate_texture_with_ao_only_sends_no_image(canvas, engine, fake_comfy, target):
    canvas.map_color = canvas.map_metal = canvas.map_roughness = False
    serve_texture(fake_comfy, {MapKind.AO})

    bpy.ops.wf_create.generate_texture(node_name=canvas.name)
    finish_job()

    assert [upload["filename"] for upload in fake_comfy.uploads] == [
        f"{canvas_token(fake_comfy)}.glb"
    ]
    assert {image.name for image in bpy.data.images} == {"T_Car_AO.png"}


def test_cancel_leaves_the_mesh_untouched(canvas, engine, fake_comfy, target):
    serve_texture(fake_comfy)
    fake_comfy.after_script = "wait"
    mesh = target.data

    bpy.ops.wf_create.generate_texture(node_name=canvas.name)
    assert fake_comfy.queued.wait(10)
    bpy.ops.wf_create.cancel_generation(node_name=canvas.name)
    finish_job()

    assert target.data == mesh
    assert [material.name for material in target.data.materials] == ["Clay"]
    assert (canvas.run_token, canvas.error) == ("", "")


def test_a_deleted_target_is_reported_and_nothing_changes(
    canvas, fake_comfy, registered, monkeypatch, target
):
    install_fake_engine(registered)
    release = threading.Event()
    monkeypatch.setattr(state, "session", FakeSession(port=fake_comfy.port, release=release))
    fake_comfy.output_root = state.engine_paths().output
    fake_comfy.output_root.mkdir(parents=True, exist_ok=True)
    serve_texture(fake_comfy)

    bpy.ops.wf_create.generate_texture(node_name=canvas.name)
    bpy.data.objects.remove(target)
    release.set()
    finish_job()

    assert "gone" in canvas.error
    assert not bpy.data.images


def test_mesh_and_texture_runs_lock_each_other(canvas, registered, monkeypatch, target):
    install_fake_engine(registered)
    monkeypatch.setattr(state, "session", FakeSession(release=threading.Event()))
    mesh_card = next(node for node in canvas.id_data.nodes if node.bl_idname == "WF_CreateNodeMesh")

    bpy.ops.wf_create.generate_texture(node_name=canvas.name)
    with pytest.raises(RuntimeError, match="already running"):
        bpy.ops.wf_create.generate(node_name=mesh_card.name)
    state.job.cancel()
    finish_job()


def test_a_mesh_with_a_uv_keeps_it_and_its_earlier_maps(canvas, engine, fake_comfy, target):
    serve_texture(fake_comfy)
    bpy.ops.wf_create.generate_texture(node_name=canvas.name)
    finish_job()
    painted = target.data
    # The engine's unwrapped GLB carries a UV; the scratch box standing in for it does not.
    painted.uv_layers.new(name="UVMap")
    canvas.map_color = canvas.map_metal = canvas.map_roughness = False
    serve_texture(fake_comfy, {MapKind.AO}, unwrap=False)
    fake_comfy.finished.clear()
    fake_comfy.prompts.clear()

    bpy.ops.wf_create.generate_texture(node_name=canvas.name)
    finish_job()

    queued = fake_comfy.prompts[0]["prompt"]
    assert not [node for node in queued.values() if node["class_type"] == "UnwrapMesh"]
    assert target.data == painted
    material = target.data.materials[0]
    bsdf = material.node_tree.nodes["Principled BSDF"]
    assert bsdf.inputs["Base Color"].links[0].from_node.image.name == "T_Car_BaseColor.png"
    assert canvas.error == ""


def test_a_shared_mesh_without_uv_is_refused(canvas, engine, target):
    twin = bpy.data.objects.new("Twin", target.data)
    bpy.context.scene.collection.objects.link(twin)

    with pytest.raises(RuntimeError, match="single user"):
        bpy.ops.wf_create.generate_texture(node_name=canvas.name)

    assert not state.job_running()


def test_a_mesh_in_edit_mode_is_refused(canvas, engine, target):
    bpy.ops.object.mode_set(mode="EDIT")

    with pytest.raises(RuntimeError, match="Edit Mode"):
        bpy.ops.wf_create.generate_texture(node_name=canvas.name)

    bpy.ops.object.mode_set(mode="OBJECT")
    assert not state.job_running()


def test_a_mesh_put_in_edit_mode_during_the_run_is_left_alone(
    canvas, fake_comfy, registered, monkeypatch, target
):
    install_fake_engine(registered)
    release = threading.Event()
    monkeypatch.setattr(state, "session", FakeSession(port=fake_comfy.port, release=release))
    fake_comfy.output_root = state.engine_paths().output
    fake_comfy.output_root.mkdir(parents=True, exist_ok=True)
    serve_texture(fake_comfy)
    mesh = target.data

    bpy.ops.wf_create.generate_texture(node_name=canvas.name)
    bpy.ops.object.mode_set(mode="EDIT")
    release.set()
    finish_job()
    bpy.ops.object.mode_set(mode="OBJECT")

    assert "Edit Mode" in canvas.error
    assert target.data == mesh
    assert not bpy.data.images


def test_a_refused_start_leaves_no_exported_mesh(canvas, registered, monkeypatch, target):
    install_fake_engine(registered)
    monkeypatch.setattr(state, "session", FakeSession())

    def not_ready(*args):
        raise RuntimeError("The engine is not ready.")

    monkeypatch.setattr(state, "start_texture", not_ready)

    with pytest.raises(RuntimeError, match="not ready"):
        bpy.ops.wf_create.generate_texture(node_name=canvas.name)

    exports = state.engine_paths().output / "wf_create"
    assert not exports.exists() or not any(exports.iterdir())


def test_generate_texture_paints_the_3d_card_mesh_not_the_selection(
    canvas, engine, fake_comfy, target
):
    serve_texture(fake_comfy)
    bpy.ops.mesh.primitive_monkey_add()
    other = bpy.context.active_object

    bpy.ops.wf_create.generate_texture(node_name=canvas.name)
    finish_job()

    assert [material.name for material in target.data.materials] == ["M_Car"]
    assert not other.data.materials


def test_a_mesh_removed_from_the_scene_is_not_painted(canvas, engine, target):
    bpy.context.scene.collection.objects.unlink(target)

    with pytest.raises(RuntimeError, match="Generate a mesh on the wired 3D card"):
        bpy.ops.wf_create.generate_texture(node_name=canvas.name)


def test_a_mesh_edited_during_the_run_is_left_alone(
    canvas, fake_comfy, registered, monkeypatch, target
):
    install_fake_engine(registered)
    release = threading.Event()
    monkeypatch.setattr(state, "session", FakeSession(port=fake_comfy.port, release=release))
    fake_comfy.output_root = state.engine_paths().output
    fake_comfy.output_root.mkdir(parents=True, exist_ok=True)
    serve_texture(fake_comfy)
    mesh = target.data

    bpy.ops.wf_create.generate_texture(node_name=canvas.name)
    mesh.vertices[0].co.x += 0.5
    release.set()
    finish_job()

    assert "changed while it was painted" in canvas.error
    assert target.data == mesh
    assert not bpy.data.images


def test_the_run_folder_is_removed_once_the_texture_is_on(canvas, engine, fake_comfy, target):
    serve_texture(fake_comfy)

    bpy.ops.wf_create.generate_texture(node_name=canvas.name)
    finish_job()

    assert not state.export_folder(canvas_token(fake_comfy)).exists()
    assert [material.name for material in target.data.materials] == ["M_Car"]


def test_a_low_poly_gets_its_copy_once_the_high_poly_is_painted(
    canvas, fake_comfy, low, monkeypatch, tmp_path
):
    serve_texture(fake_comfy)
    bend = save_image(tmp_path / "bend.png", 8, 8)
    copied = CopiedMaps({MapKind.NORMAL: bend}, numpy.zeros((4, 2)))
    monkeypatch.setattr(state, "copy_maps", lambda *_: copied)

    bpy.ops.wf_create.generate_texture(node_name=canvas.name)
    token = canvas.run_token
    state.job.join(10)
    interval = completion.poll()

    # The timer goes on for the copy, and so does the card.
    assert interval == completion._POLL_SECONDS
    assert canvas.run_token == token
    assert painted(bpy.data.objects["Car"])
    assert not painted(low)
    finish_job()
    assert (canvas.run_token, canvas.error) == ("", "")
    assert set(earlier_maps(low, frozenset())) == {MapKind.NORMAL}
