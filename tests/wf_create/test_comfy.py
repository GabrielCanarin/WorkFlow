import pytest
from fake_comfy import PROMPT_ID

from wf_create.runtime.comfy import ComfyClient
from wf_create.runtime.engine import EngineError, free_port

NODES = {"1": {"class_type": "LoadImage", "inputs": {"image": "a.png"}}}
REFUSAL = {
    "error": {
        "type": "prompt_outputs_failed_validation",
        "message": "Prompt outputs failed validation",
        "details": "",
    },
    "node_errors": {
        "12": {
            "errors": [
                {
                    "message": "Value not in list",
                    "details": "sampler_name: 'fast' not in ['euler']",
                }
            ],
            "class_type": "KSampler",
        }
    },
}


def test_upload_returns_the_stored_name(fake_comfy, tmp_path):
    image = tmp_path / "shark.png"
    image.write_bytes(b"\x89PNG fake bytes")

    name = ComfyClient(fake_comfy.port).upload_image(image)

    assert name == "wf_create/shark.png"
    upload = fake_comfy.uploads[0]
    assert upload["filename"] == "shark.png"
    assert upload["data"] == b"\x89PNG fake bytes"
    assert upload["fields"] == {"subfolder": "wf_create", "overwrite": "true"}


def test_upload_streams_a_file_larger_than_one_chunk(fake_comfy, tmp_path):
    image = tmp_path / "large.png"
    data = bytes(range(256)) * 10_000
    image.write_bytes(data)

    ComfyClient(fake_comfy.port).upload_image(image)

    assert fake_comfy.uploads[0]["data"] == data


def test_upload_without_subfolder_returns_the_bare_name(fake_comfy, tmp_path, monkeypatch):
    image = tmp_path / "shark.png"
    image.write_bytes(b"png")
    monkeypatch.setattr(fake_comfy, "_upload", lambda *arguments: {"name": "shark (1).png"})

    assert ComfyClient(fake_comfy.port).upload_image(image) == "shark (1).png"


def test_queue_returns_the_prompt_id_and_sends_the_client_id(fake_comfy):
    prompt_id = ComfyClient(fake_comfy.port).queue(NODES, "client-a")

    assert prompt_id == PROMPT_ID
    assert fake_comfy.prompts == [{"prompt": NODES, "client_id": "client-a"}]


def test_queue_raises_with_the_node_error(fake_comfy):
    fake_comfy.prompt_error = REFUSAL

    with pytest.raises(EngineError) as raised:
        ComfyClient(fake_comfy.port).queue(NODES, "client-a")

    message = str(raised.value)
    assert "Prompt outputs failed validation" in message
    assert "Node 12 (KSampler): Value not in list" in message
    assert "Value not in list: sampler_name: 'fast' not in ['euler']" in message


def test_queue_raises_with_the_error_details_when_no_node_failed(fake_comfy):
    fake_comfy.prompt_error = {
        "error": {"type": "invalid_prompt", "message": "Bad graph", "details": "no outputs"},
        "node_errors": {},
    }

    with pytest.raises(EngineError, match="Bad graph: no outputs"):
        ComfyClient(fake_comfy.port).queue(NODES, "client-a")


def test_history_is_none_while_the_prompt_runs(fake_comfy):
    fake_comfy.after_script = "hold"
    fake_comfy.history_entry = {"outputs": {}, "status": {"status_str": "success"}}
    client = ComfyClient(fake_comfy.port)
    client.queue(NODES, "client-a")

    assert client.history(PROMPT_ID) is None


def test_history_returns_the_entry_when_finished(fake_comfy):
    entry = {"outputs": {"9": {"images": []}}, "status": {"status_str": "success"}}
    fake_comfy.history_entry = entry
    client = ComfyClient(fake_comfy.port)
    client.queue(NODES, "client-a")

    assert client.history(PROMPT_ID) == entry


def test_interrupt_names_the_prompt(fake_comfy):
    ComfyClient(fake_comfy.port).interrupt(PROMPT_ID)

    assert fake_comfy.interrupted == [{"prompt_id": PROMPT_ID}]


def test_delete_queued_drops_the_prompt_from_the_queue(fake_comfy):
    ComfyClient(fake_comfy.port).delete_queued(PROMPT_ID)

    assert fake_comfy.deleted == [PROMPT_ID]


def test_client_raises_engine_error_when_the_engine_is_down():
    client = ComfyClient(free_port(), timeout=1.0)

    with pytest.raises(EngineError, match="did not answer"):
        client.history(PROMPT_ID)


def test_upload_model_goes_to_the_folder_load3d_reads(fake_comfy, tmp_path):
    mesh = tmp_path / "car.glb"
    mesh.write_bytes(b"glTF")

    name = ComfyClient(fake_comfy.port).upload_model(mesh)

    assert name == "3d/car.glb"
    assert fake_comfy.uploads[0]["fields"] == {"subfolder": "3d", "overwrite": "true"}


def test_free_unloads_the_models_and_frees_the_memory(fake_comfy):
    ComfyClient(fake_comfy.port).free()

    assert fake_comfy.frees == [(0, {"unload_models": True, "free_memory": True})]
