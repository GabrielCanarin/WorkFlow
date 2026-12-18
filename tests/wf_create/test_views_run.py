import pytest
from fake_comfy import PROMPT_ID, event

from wf_create.core.sides import View
from wf_create.core.views import ViewsGraph
from wf_create.runtime.comfy import ComfyClient
from wf_create.runtime.generation import GenerationCancelled, GenerationError
from wf_create.runtime.views import run_views

GRAPH = ViewsGraph(
    nodes={
        "1": {"class_type": "LoadImage", "inputs": {"image": ""}},
        "2": {"class_type": "Turn", "inputs": {"image": ["1", 0]}},
        "3": {"class_type": "SaveImage", "inputs": {"images": ["2", 0]}},
        "4": {"class_type": "SaveImage", "inputs": {"images": ["2", 1]}},
    },
    weights={"2": (1.0, "Drawing")},
    saves={View.BACK: "3", View.LEFT: "4"},
)


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "dress.png"
    path.write_bytes(b"png")
    return path


def finish(fake_comfy, outputs: dict) -> None:
    fake_comfy.script = [event("executing", node=None, prompt_id=PROMPT_ID)]
    fake_comfy.history_entry = {
        "outputs": outputs,
        "status": {"status_str": "success", "completed": True, "messages": []},
    }


def run(fake_comfy, image, cancelled=lambda: False) -> dict:
    return run_views(
        ComfyClient(fake_comfy.port),
        GRAPH,
        image,
        fake_comfy.output_root,
        lambda fraction, message: None,
        cancelled,
        poll_seconds=0.05,
    )


def test_run_views_uploads_the_image_and_returns_each_view(fake_comfy, image):
    finish(
        fake_comfy,
        {
            "3": {"images": [fake_comfy.write_output("view_back_00001_.png", subfolder="v")]},
            "4": {"images": [fake_comfy.write_output("view_left_00001_.png", subfolder="v")]},
        },
    )

    views = run(fake_comfy, image)

    root = fake_comfy.output_root
    assert views == {
        View.BACK: root / "v" / "view_back_00001_.png",
        View.LEFT: root / "v" / "view_left_00001_.png",
    }
    assert fake_comfy.prompts[0]["prompt"]["1"]["inputs"]["image"] == "wf_create/dress.png"


def test_run_views_names_the_missing_view(fake_comfy, image):
    finish(
        fake_comfy,
        {"3": {"images": [fake_comfy.write_output("view_back_00001_.png", subfolder="v")]}},
    )

    with pytest.raises(GenerationError, match="left view"):
        run(fake_comfy, image)


def test_run_views_cancelled_before_queueing_sends_nothing(fake_comfy, image):
    with pytest.raises(GenerationCancelled):
        run(fake_comfy, image, cancelled=lambda: True)

    assert fake_comfy.prompts == []
