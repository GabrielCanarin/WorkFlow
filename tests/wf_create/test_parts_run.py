import pytest
from fake_comfy import PROMPT_ID, event

from wf_create.core.parts_graph import PartsGraph, SuggestGraph
from wf_create.runtime.comfy import ComfyClient
from wf_create.runtime.generation import GenerationError, run_parts, run_suggest

PARTS = PartsGraph(
    nodes={
        "1": {"class_type": "LoadImage", "inputs": {"image": ""}},
        "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
        "3": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
    },
    weights={"2": (0.5, "Drawing the hat"), "3": (0.5, "Drawing the dress")},
    part_nodes=("2", "3"),
)
SUGGEST = SuggestGraph(
    nodes={
        "1": {"class_type": "LoadImage", "inputs": {"image": ""}},
        "2": {"class_type": "PreviewAny", "inputs": {"source": ["1", 0]}},
    },
    weights={"2": (1.0, "Looking for parts")},
    text_node="2",
)


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "witch.png"
    path.write_bytes(b"png")
    return path


def finish(fake_comfy, outputs: dict) -> None:
    fake_comfy.history_entry = {
        "outputs": outputs,
        "status": {"status_str": "success", "completed": True, "messages": []},
    }
    fake_comfy.script = [event("execution_success", prompt_id=PROMPT_ID)]


def test_run_parts_returns_every_variation_of_every_part_in_order(fake_comfy, image):
    finish(
        fake_comfy,
        {
            "2": {
                "images": [
                    fake_comfy.write_output("part_0_00001_.png", subfolder="run"),
                    fake_comfy.write_output("part_0_00002_.png", subfolder="run"),
                ]
            },
            "3": {"images": [fake_comfy.write_output("part_1_00001_.png", subfolder="run")]},
        },
    )

    result = run_parts(
        ComfyClient(fake_comfy.port),
        PARTS,
        image,
        fake_comfy.output_root,
        lambda fraction, message: None,
        lambda: False,
        poll_seconds=0.05,
    )

    root = fake_comfy.output_root / "run"
    assert result == [
        [root / "part_0_00001_.png", root / "part_0_00002_.png"],
        [root / "part_1_00001_.png"],
    ]
    assert fake_comfy.prompts[0]["prompt"]["1"]["inputs"]["image"] == "wf_create/witch.png"


def test_run_parts_fails_when_a_part_has_no_image(fake_comfy, image):
    finish(fake_comfy, {"2": {"images": [fake_comfy.write_output("part_0_00001_.png")]}})

    with pytest.raises(GenerationError, match="part 2"):
        run_parts(
            ComfyClient(fake_comfy.port),
            PARTS,
            image,
            fake_comfy.output_root,
            lambda fraction, message: None,
            lambda: False,
            poll_seconds=0.05,
        )


def test_run_suggest_returns_the_parsed_names(fake_comfy, image):
    finish(fake_comfy, {"2": {"text": ["Hat\n2. Cloak\nhat"]}})

    names = run_suggest(
        ComfyClient(fake_comfy.port),
        SUGGEST,
        image,
        lambda fraction, message: None,
        lambda: False,
        poll_seconds=0.05,
    )

    assert names == ["Hat", "Cloak"]
