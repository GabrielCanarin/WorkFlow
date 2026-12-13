import pytest
from fake_comfy import PROMPT_ID, event

from wf_create.core.texture_graph import MapKind, TextureGraph
from wf_create.runtime.comfy import ComfyClient
from wf_create.runtime.generation import (
    GenerationCancelled,
    GenerationError,
    TextureResult,
    run_texture,
)

PAINTED = TextureGraph(
    nodes={
        "1": {"class_type": "Load3DAdvanced", "inputs": {"model_file": ""}},
        "2": {"class_type": "LoadImage", "inputs": {"image": ""}},
        "3": {"class_type": "Paint", "inputs": {"mesh": ["1", 0], "image": ["2", 0]}},
        "4": {"class_type": "SaveGLB", "inputs": {"mesh": ["1", 0]}},
        "5": {"class_type": "SaveImage", "inputs": {"images": ["3", 0]}},
        "6": {"class_type": "SaveImage", "inputs": {"images": ["3", 1]}},
    },
    weights={"3": (1.0, "Painting")},
    map_nodes={MapKind.COLOR: "5", MapKind.AO: "6"},
    mesh_node="4",
)
AO_ONLY = TextureGraph(
    nodes={
        "1": {"class_type": "Load3DAdvanced", "inputs": {"model_file": ""}},
        "2": {"class_type": "Bake", "inputs": {"mesh": ["1", 0]}},
        "3": {"class_type": "SaveGLB", "inputs": {"mesh": ["1", 0]}},
        "4": {"class_type": "SaveImage", "inputs": {"images": ["2", 0]}},
    },
    weights={"2": (1.0, "Baking")},
    map_nodes={MapKind.AO: "4"},
    mesh_node="3",
)


@pytest.fixture
def files(tmp_path):
    mesh = tmp_path / "car.glb"
    mesh.write_bytes(b"glTF")
    image = tmp_path / "car.png"
    image.write_bytes(b"png")
    return mesh, image


def finish(fake_comfy, outputs: dict) -> None:
    fake_comfy.script = [event("executing", node=None, prompt_id=PROMPT_ID)]
    fake_comfy.history_entry = {
        "outputs": outputs,
        "status": {"status_str": "success", "completed": True, "messages": []},
    }


def run(fake_comfy, graph, mesh, image, cancelled=lambda: False) -> TextureResult:
    return run_texture(
        ComfyClient(fake_comfy.port),
        graph,
        mesh,
        image,
        fake_comfy.output_root,
        lambda fraction, message: None,
        cancelled,
        poll_seconds=0.05,
    )


def test_run_texture_uploads_both_files_and_returns_every_map(fake_comfy, files):
    mesh, image = files
    finish(
        fake_comfy,
        {
            "4": {"3d": [fake_comfy.write_output("tex_mesh_00001_.glb", b"glb", "t")]},
            "5": {"images": [fake_comfy.write_output("tex_color_00001_.png", subfolder="t")]},
            "6": {"images": [fake_comfy.write_output("tex_ao_00001_.png", subfolder="t")]},
        },
    )

    result = run(fake_comfy, PAINTED, mesh, image)

    queued = fake_comfy.prompts[0]["prompt"]
    assert queued["1"]["inputs"]["model_file"] == "3d/car.glb"
    assert queued["2"]["inputs"]["image"] == "wf_create/car.png"
    assert result.glb.name == "tex_mesh_00001_.glb"
    assert {kind: path.name for kind, path in result.maps.items()} == {
        MapKind.COLOR: "tex_color_00001_.png",
        MapKind.AO: "tex_ao_00001_.png",
    }


def test_run_texture_without_painting_skips_the_image(fake_comfy, files):
    mesh, _ = files
    finish(
        fake_comfy,
        {
            "3": {"3d": [fake_comfy.write_output("m.glb")]},
            "4": {"images": [fake_comfy.write_output("ao.png")]},
        },
    )

    result = run(fake_comfy, AO_ONLY, mesh, None)

    assert [upload["filename"] for upload in fake_comfy.uploads] == ["car.glb"]
    assert set(result.maps) == {MapKind.AO}


def test_run_texture_that_paints_needs_an_image(fake_comfy, files):
    mesh, _ = files

    with pytest.raises(GenerationError, match="source image"):
        run(fake_comfy, PAINTED, mesh, None)

    assert fake_comfy.prompts == []


def test_run_texture_reports_a_missing_map(fake_comfy, files):
    mesh, image = files
    finish(
        fake_comfy,
        {
            "4": {"3d": [fake_comfy.write_output("m.glb")]},
            "5": {"images": [fake_comfy.write_output("c.png")]},
        },
    )

    with pytest.raises(GenerationError, match="ao map"):
        run(fake_comfy, PAINTED, mesh, image)


def test_run_texture_cancelled_before_queueing_sends_nothing(fake_comfy, files):
    mesh, image = files

    with pytest.raises(GenerationCancelled):
        run(fake_comfy, PAINTED, mesh, image, cancelled=lambda: True)

    assert fake_comfy.uploads == []
    assert fake_comfy.prompts == []


def test_run_texture_interrupts_on_cancel(fake_comfy, files):
    mesh, image = files
    fake_comfy.after_script = "hold"
    fake_comfy.script = [event("executing", node="3", prompt_id=PROMPT_ID)]

    with pytest.raises(GenerationCancelled):
        run(fake_comfy, PAINTED, mesh, image, cancelled=lambda: bool(fake_comfy.prompts))

    assert fake_comfy.deleted == [PROMPT_ID]
