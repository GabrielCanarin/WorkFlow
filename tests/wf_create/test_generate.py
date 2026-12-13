import math
import re
import threading

import bpy
import pytest
from blend_builders import export_glb, save_image, stage_one_reference
from engine_doubles import FakeSession, install_fake_engine
from fake_comfy import PROMPT_ID, event

from wf_create import completion, state
from wf_create.canvas.tree import ensure_canvas
from wf_create.core.graphs import MeshRequest, image_to_mesh
from wf_create.core.profiles import Profile
from wf_create.operators.generate import WF_CREATE_OT_generate
from wf_create.operators.versions import WF_CREATE_OT_pick_version
from wf_create.runtime.generation import OUT_OF_MEMORY, MeshResult
from wf_create.runtime.jobs import Outcome

pytestmark = pytest.mark.blender


@pytest.fixture
def canvas(registered, tmp_path):
    bpy.ops.wm.read_homefile(use_empty=True)
    tree = ensure_canvas(bpy.data)
    image = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeImage")
    mesh = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeMesh")
    picture = save_image(tmp_path / "shark.png", 10, 20, white_rows=range(5, 15))
    reference = stage_one_reference(picture, 1.8)
    reference.location = (2.0, 3.0, 0.9)
    image.reference = reference
    return image, mesh


@pytest.fixture
def engine(registered, monkeypatch, fake_comfy):
    install_fake_engine(registered)
    session = FakeSession(port=fake_comfy.port)
    monkeypatch.setattr(state, "session", session)
    fake_comfy.output_root = state.engine_paths().output
    fake_comfy.output_root.mkdir(parents=True, exist_ok=True)
    return session


def serve_result(fake_comfy, mask_rows: range) -> None:
    request = MeshRequest("shark.png", True, 30_000, 1, "wf_create/run/", Profile.LIGHT)
    graph = image_to_mesh(request)
    folder = fake_comfy.output_root / "wf_create" / "run"
    folder.mkdir(parents=True)
    export_glb(folder / "mesh_00001_.glb", [(0.0, 0.0, 1.0)])
    save_image(folder / "crop_00001_.png", 4, 4)
    save_image(folder / "mask_00001_.png", 10, 20, white_rows=mask_rows)

    def saved(name: str) -> dict:
        return {"filename": name, "subfolder": "wf_create/run", "type": "output"}

    fake_comfy.script = [event("executing", node=None, prompt_id=PROMPT_ID)]
    fake_comfy.history_entry = {
        "outputs": {
            graph.mesh_node: {"3d": [saved("mesh_00001_.glb")]},
            graph.crop_node: {"images": [saved("crop_00001_.png")]},
            graph.mask_node: {"images": [saved("mask_00001_.png")]},
        },
        "status": {"status_str": "success", "completed": True, "messages": []},
    }


def finish_job() -> None:
    state.job.join(10)
    completion.poll()


def created_versions() -> list[bpy.types.Object]:
    return [obj for obj in bpy.data.objects if obj.get("wf_stage") == "create"]


def test_generate_refuses_when_core_models_are_missing(canvas, registered):
    install_fake_engine(registered, finished=False)
    _, mesh = canvas

    with pytest.raises(RuntimeError, match="not finished"):
        bpy.ops.wf_create.generate(node_name=mesh.name)

    assert not state.job_running()
    assert mesh.run_token == ""


def test_generate_refuses_when_the_engine_is_not_installed(canvas):
    _, mesh = canvas

    with pytest.raises(RuntimeError, match="not installed"):
        bpy.ops.wf_create.generate(node_name=mesh.name)

    assert not state.job_running()


def test_generate_refuses_when_the_image_is_missing(canvas, engine):
    image, mesh = canvas
    image.source = "FILE"
    image.image_path = "/nowhere/shark.png"

    with pytest.raises(RuntimeError, match=r"image file is missing.*shark\.png"):
        bpy.ops.wf_create.generate(node_name=mesh.name)

    assert not state.job_running()
    assert not engine.started


def test_generate_refuses_a_card_without_an_image_card(canvas, engine):
    _, mesh = canvas
    mesh.id_data.links.clear()

    with pytest.raises(RuntimeError, match="Connect an Image card"):
        bpy.ops.wf_create.generate(node_name=mesh.name)

    assert not state.job_running()


def test_generate_starts_one_job_and_refuses_a_second(canvas, registered, monkeypatch):
    install_fake_engine(registered)
    release = threading.Event()
    monkeypatch.setattr(state, "session", FakeSession(release=release))
    _, mesh = canvas

    first = bpy.ops.wf_create.generate(node_name=mesh.name)
    with pytest.raises(RuntimeError, match="already running"):
        bpy.ops.wf_create.generate(node_name=mesh.name)
    running = state.job_running()
    bpy.ops.wf_create.cancel_generation(node_name=mesh.name)
    finish_job()

    assert first == {"FINISHED"}
    assert running
    assert not created_versions()


def test_generate_marks_the_card_with_a_run_token(canvas, registered, monkeypatch):
    install_fake_engine(registered)
    release = threading.Event()
    monkeypatch.setattr(state, "session", FakeSession(release=release))
    _, mesh = canvas

    bpy.ops.wf_create.generate(node_name=mesh.name)
    token = mesh.run_token
    running = state.generation_running(token)
    state.job.cancel()
    finish_job()

    assert re.fullmatch(r"[0-9a-f]{32}", token)
    assert running
    assert mesh.run_token == ""


def test_a_generation_never_imports_into_another_file(canvas, engine, fake_comfy, monkeypatch):
    serve_result(fake_comfy, range(5, 15))
    release = threading.Event()
    monkeypatch.setattr(state, "session", FakeSession(port=fake_comfy.port, release=release))
    _, mesh = canvas
    bpy.ops.wf_create.generate(node_name=mesh.name)

    bpy.ops.wm.read_homefile(use_empty=True)
    other = next(
        node for node in ensure_canvas(bpy.data).nodes if node.bl_idname == "WF_CreateNodeMesh"
    )
    release.set()
    finish_job()

    assert state.job.snapshot().outcome is Outcome.DONE
    assert not created_versions()
    assert len(other.versions) == 0


def test_cancel_generation_leaves_a_job_that_is_not_the_cards_generation(canvas):
    _, mesh = canvas
    mesh.run_token = "0" * 32
    release = threading.Event()
    seen: list[bool] = []

    def install(report, cancelled) -> None:
        release.wait(5)
        seen.append(cancelled())

    state.job.start(install)
    with pytest.raises(RuntimeError, match="No generation"):
        bpy.ops.wf_create.cancel_generation(node_name=mesh.name)
    release.set()
    state.job.join(5)

    assert seen == [False]


def test_cancel_interrupts_and_imports_nothing(canvas, engine, fake_comfy, tmp_path):
    serve_result(fake_comfy, range(5, 15))
    fake_comfy.after_script = "wait"
    _, mesh = canvas

    bpy.ops.wf_create.generate(node_name=mesh.name)
    assert fake_comfy.queued.wait(10)
    bpy.ops.wf_create.cancel_generation(node_name=mesh.name)
    finish_job()

    assert fake_comfy.interrupts >= 1
    assert not created_versions()
    assert len(mesh.versions) == 0
    assert (mesh.run_token, mesh.error) == ("", "")
    assert not state.job_running()


def test_a_cancel_once_the_engine_finished_imports_nothing(
    canvas, engine, fake_comfy, monkeypatch, tmp_path
):
    serve_result(fake_comfy, range(5, 15))
    folder = fake_comfy.output_root / "wf_create" / "run"
    result = MeshResult(
        folder / "mesh_00001_.glb", folder / "crop_00001_.png", folder / "mask_00001_.png"
    )

    def finished_then_cancelled(*arguments: object, **options: object) -> MeshResult:
        state.job.cancel()
        return result

    monkeypatch.setattr(state, "run_mesh", finished_then_cancelled)
    _, mesh = canvas

    bpy.ops.wf_create.generate(node_name=mesh.name)
    finish_job()

    assert state.job.snapshot().outcome is Outcome.CANCELLED
    assert not created_versions()
    assert mesh.error == ""


def test_start_generation_returns_the_note_about_vanished_reused_models(
    canvas, engine, fake_comfy, monkeypatch, tmp_path
):
    serve_result(fake_comfy, range(5, 15))
    monkeypatch.setattr(state.installer, "validate_reused", lambda paths: ["birefnet"])
    request = MeshRequest("shark.png", True, 30_000, 1, "wf_create/run/", Profile.LIGHT)

    run, note = state.start_generation(request, tmp_path / "shark.png", Profile.LIGHT, "a" * 32)
    state.job.join(10)

    assert "birefnet" in note
    assert run.result is not None


def test_generate_end_to_end_with_the_fake_engine(canvas, engine, fake_comfy, tmp_path):
    serve_result(fake_comfy, range(5, 15))
    image, mesh = canvas

    result = bpy.ops.wf_create.generate(node_name=mesh.name)
    finish_job()

    assert result == {"FINISHED"}
    assert engine.started
    [version] = created_versions()
    assert version.name == "Shark v1"
    assert [item.name for item in version.users_collection] == ["WF Create"]
    assert "WF Create" in bpy.context.scene.collection.children
    assert version.dimensions.z == pytest.approx(0.9)
    assert tuple(version.location) == pytest.approx((2.0, 3.0, 0.0))
    assert version["wf_source_image"] == str(tmp_path / "shark.png")
    assert [entry.object for entry in mesh.versions] == [version]
    assert (mesh.chosen, mesh.run_token, mesh.error) == (1, "", "")
    prompt = fake_comfy.prompts[0]["prompt"]
    prefixes = {
        node["inputs"]["filename_prefix"]
        for node in prompt.values()
        if "filename_prefix" in node["inputs"]
    }
    assert len(prefixes) == 3
    assert all(re.fullmatch(r"wf_create/[0-9a-f]{32}/(mesh|crop|mask)", item) for item in prefixes)
    assert image.reference is not None


def test_generate_measures_a_rotated_and_scaled_reference_along_its_image_height(
    canvas, engine, fake_comfy, tmp_path
):
    serve_result(fake_comfy, range(5, 15))
    image, mesh = canvas
    image.reference.rotation_euler = (math.pi / 2, 0.0, 0.0)
    image.reference.scale = (4.0, 2.0, 0.5)
    bpy.context.view_layer.update()

    bpy.ops.wf_create.generate(node_name=mesh.name)
    finish_job()

    [version] = created_versions()
    assert version.dimensions.z == pytest.approx(1.8)


def queued_classes(fake_comfy) -> set[str]:
    return {node["class_type"] for node in fake_comfy.prompts[0]["prompt"].values()}


def test_generate_skips_background_removal_for_a_transparent_image(
    canvas, engine, fake_comfy, tmp_path
):
    serve_result(fake_comfy, range(5, 15))
    image, mesh = canvas
    image.source = "FILE"
    image.image_path = str(save_image(tmp_path / "cutout.png", 10, 20, range(5, 15), 0.0))

    bpy.ops.wf_create.generate(node_name=mesh.name)
    finish_job()

    assert "RemoveBackground" not in queued_classes(fake_comfy)
    assert "InvertMask" in queued_classes(fake_comfy)


@pytest.mark.parametrize("background_alpha", [None, 1.0])
def test_generate_removes_the_background_of_an_opaque_image(
    canvas, engine, fake_comfy, tmp_path, background_alpha
):
    serve_result(fake_comfy, range(5, 15))
    image, mesh = canvas
    image.source = "FILE"
    image.image_path = str(
        save_image(tmp_path / "photo.png", 10, 20, range(5, 15), background_alpha)
    )

    bpy.ops.wf_create.generate(node_name=mesh.name)
    finish_job()

    assert "RemoveBackground" in queued_classes(fake_comfy)


def test_generate_keeps_the_background_when_the_card_says_so(canvas, engine, fake_comfy):
    serve_result(fake_comfy, range(5, 15))
    image, mesh = canvas
    image.remove_background = False

    bpy.ops.wf_create.generate(node_name=mesh.name)
    finish_job()

    assert "RemoveBackground" not in queued_classes(fake_comfy)


def test_two_generations_use_different_seeds_and_add_versions(canvas, engine, fake_comfy, tmp_path):
    serve_result(fake_comfy, range(5, 15))
    _, mesh = canvas

    bpy.ops.wf_create.generate(node_name=mesh.name)
    finish_job()
    bpy.ops.wf_create.generate(node_name=mesh.name)
    finish_job()

    seeds = [
        {node["inputs"]["seed"] for node in body["prompt"].values() if "seed" in node["inputs"]}
        for body in fake_comfy.prompts
    ]
    assert seeds[0] != seeds[1]
    assert [entry.version for entry in mesh.versions] == [1, 2]
    assert [obj.hide_viewport for obj in created_versions()] == [True, False]


def test_generate_without_reference_uses_the_typed_height_at_the_cursor(
    canvas, engine, fake_comfy, tmp_path
):
    serve_result(fake_comfy, range(5, 15))
    image, mesh = canvas
    image.source = "FILE"
    image.image_path = str(tmp_path / "shark.png")
    image.height = 2.5
    bpy.context.scene.cursor.location = (4.0, 5.0, 1.0)

    bpy.ops.wf_create.generate(node_name=mesh.name)
    finish_job()

    [version] = created_versions()
    assert version.dimensions.z == pytest.approx(2.5)
    assert tuple(version.location) == pytest.approx((4.0, 5.0, 1.0))


def test_generate_puts_the_engine_failure_on_the_card(canvas, engine, fake_comfy):
    fake_comfy.after_script = "wait"
    fake_comfy.script = [
        event(
            "execution_error",
            prompt_id=PROMPT_ID,
            node_id="2",
            node_type="Shape",
            exception_message="CUDA out of memory",
        )
    ]
    _, mesh = canvas

    bpy.ops.wf_create.generate(node_name=mesh.name)
    finish_job()

    assert mesh.error == OUT_OF_MEMORY
    assert mesh.run_token == ""
    assert not created_versions()


def test_generate_puts_an_empty_mask_on_the_card(canvas, engine, fake_comfy, tmp_path):
    serve_result(fake_comfy, range(0))
    _, mesh = canvas

    bpy.ops.wf_create.generate(node_name=mesh.name)
    finish_job()

    assert "empty" in mesh.error
    assert not created_versions()
    assert not [obj for obj in bpy.data.objects if obj.type == "MESH"]


def test_pick_version_leaves_one_visible(canvas, engine, fake_comfy, tmp_path):
    serve_result(fake_comfy, range(5, 15))
    _, mesh = canvas
    for _ in range(3):
        bpy.ops.wf_create.generate(node_name=mesh.name)
        finish_job()

    result = bpy.ops.wf_create.pick_version(node_name=mesh.name, version=2)

    assert result == {"FINISHED"}
    assert mesh.chosen == 2
    shown = [obj["wf_version"] for obj in created_versions() if not obj.hide_viewport]
    rendered = [obj["wf_version"] for obj in created_versions() if not obj.hide_render]
    assert shown == rendered == [2]


def test_pick_version_refuses_an_unknown_version(canvas):
    _, mesh = canvas

    with pytest.raises(RuntimeError, match="no version 4"):
        bpy.ops.wf_create.pick_version(node_name=mesh.name, version=4)

    assert mesh.chosen == 0


def test_the_card_operators_support_undo():
    assert "UNDO" in WF_CREATE_OT_pick_version.bl_options
    assert "UNDO" in WF_CREATE_OT_generate.bl_options
