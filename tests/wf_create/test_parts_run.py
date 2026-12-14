import pytest
from fake_comfy import PROMPT_ID, event
from png_files import SKIN, centered, png_bytes

from wf_create.core.part_prompts import Kind, Subject
from wf_create.core.parts_graph import PartsRequest, parts_graph, suggest_graph
from wf_create.runtime.comfy import ComfyClient
from wf_create.runtime.generation import GenerationError
from wf_create.runtime.parts import REDO_FOLDER, run_parts, run_suggest

WITCH = Subject("witch", Kind.PERSON)
GOOD = png_bytes(16, 16, centered())
CUT = png_bytes(16, 16, (0, 4, 8, 12))
SKINNY = png_bytes(16, 16, centered(), SKIN)


def witch_request(*parts: str, variations: int = 2) -> PartsRequest:
    return PartsRequest(
        parts=parts, variations=variations, seed=5, prefix="run/", known=parts, subject=WITCH
    )


@pytest.fixture
def files(tmp_path):
    image = tmp_path / "witch.png"
    image.write_bytes(GOOD)
    body = tmp_path / "base_body.png"
    body.write_bytes(GOOD)
    return image, body


def entry(fake_comfy, request: PartsRequest, checks: list[list[bytes]], tag: str) -> dict:
    graph = parts_graph(request)
    outputs = {}
    for index, (part, check) in enumerate(zip(graph.part_nodes, graph.check_nodes, strict=True)):
        outputs[part] = {
            "images": [
                fake_comfy.write_output(f"{tag}_{index}_{n}.png", subfolder="run")
                for n in range(len(checks[index]))
            ]
        }
        outputs[check] = {
            "images": [
                fake_comfy.write_output(f"{tag}_{index}_{n}.png", data, subfolder="run/check")
                for n, data in enumerate(checks[index])
            ]
        }
    return {"outputs": outputs, "status": {"status_str": "success", "completed": True}}


def run(fake_comfy, request, files, reports=None):
    fake_comfy.script = [event("execution_success", prompt_id=PROMPT_ID)]
    image, body = files
    return run_parts(
        ComfyClient(fake_comfy.port),
        request,
        image,
        body,
        fake_comfy.output_root,
        (lambda f, m: reports.append(round(f, 3))) if reports is not None else lambda f, m: None,
        lambda: False,
        poll_seconds=0.05,
    )


def test_run_parts_returns_every_variation_in_order_without_redos(fake_comfy, files):
    request = witch_request("Hat", "Dress")
    fake_comfy.history_entries = [entry(fake_comfy, request, [[GOOD, GOOD], [GOOD]], "a")]

    result = run(fake_comfy, request, files)

    root = fake_comfy.output_root / "run"
    assert result == [[root / "a_0_0.png", root / "a_0_1.png"], [root / "a_1_0.png"]]
    assert len(fake_comfy.prompts) == 1
    assert [upload["filename"] for upload in fake_comfy.uploads] == ["witch.png"]


def test_run_parts_uploads_the_base_body_for_a_person_body(fake_comfy, files):
    request = witch_request("Body", variations=1)
    fake_comfy.history_entries = [entry(fake_comfy, request, [[GOOD]], "a")]

    run(fake_comfy, request, files)

    graph = parts_graph(request)
    queued = fake_comfy.prompts[0]["prompt"]
    assert queued[graph.image_node]["inputs"]["image"] == "wf_create/witch.png"
    assert queued[graph.body_node]["inputs"]["image"] == "wf_create/base_body.png"


def test_run_parts_redraws_only_the_failed_images_once(fake_comfy, files):
    request = witch_request("Hat", "Dress")
    first = entry(fake_comfy, request, [[GOOD, CUT], [SKINNY, GOOD]], "a")
    redo = PartsRequest(
        parts=("Hat", "Dress"),
        variations=2,
        seed=1005,
        prefix=f"run/{REDO_FOLDER}",
        known=("Hat", "Dress"),
        subject=WITCH,
        counts=(1, 1),
    )
    fake_comfy.history_entries = [first, entry(fake_comfy, redo, [[GOOD], [GOOD]], "b")]
    reports: list[float] = []

    result = run(fake_comfy, request, files, reports)

    root = fake_comfy.output_root / "run"
    assert result == [
        [root / "a_0_0.png", root / "b_0_0.png"],
        [root / "b_1_0.png", root / "a_1_1.png"],
    ]
    second = fake_comfy.prompts[1]["prompt"]
    latents = [
        n["inputs"]["batch_size"]
        for n in second.values()
        if n["class_type"] == "EmptySD3LatentImage"
    ]
    assert latents == [1, 1, 1, 1]
    seeds = [n["inputs"]["seed"] for n in second.values() if n["class_type"] == "KSampler"]
    assert seeds == [1005, 1005, 1006, 1006]
    assert reports == sorted(reports)
    assert len(fake_comfy.uploads) == 1


def test_run_parts_keeps_the_first_image_when_the_redo_fails_too(fake_comfy, files):
    request = witch_request("Hat", variations=1)
    redo = PartsRequest(
        parts=("Hat",),
        variations=1,
        seed=1005,
        prefix=f"run/{REDO_FOLDER}",
        known=("Hat",),
        subject=WITCH,
        counts=(1,),
    )
    fake_comfy.history_entries = [
        entry(fake_comfy, request, [[CUT]], "a"),
        entry(fake_comfy, redo, [[CUT]], "b"),
    ]

    result = run(fake_comfy, request, files)

    assert result == [[fake_comfy.output_root / "run" / "a_0_0.png"]]


def test_run_parts_fails_when_a_part_has_no_image(fake_comfy, files):
    request = witch_request("Hat", "Dress")
    graph = parts_graph(request)
    fake_comfy.history_entries = [
        {
            "outputs": {graph.part_nodes[0]: {"images": [fake_comfy.write_output("x.png")]}},
            "status": {"status_str": "success", "completed": True},
        }
    ]

    with pytest.raises(GenerationError, match="part 2"):
        run(fake_comfy, request, files)


def test_run_suggest_returns_the_parsed_suggestion(fake_comfy, files):
    graph = suggest_graph()
    fake_comfy.history_entry = {
        "outputs": {graph.text_node: {"text": ["witch | PERSON\nHat\n2. Cloak\nhat"]}},
        "status": {"status_str": "success", "completed": True},
    }
    fake_comfy.script = [event("execution_success", prompt_id=PROMPT_ID)]

    suggestion = run_suggest(
        ComfyClient(fake_comfy.port),
        graph,
        files[0],
        lambda fraction, message: None,
        lambda: False,
        poll_seconds=0.05,
    )

    assert suggestion.subject == WITCH
    assert suggestion.names == ("Body", "Head", "Hair", "Hat", "Cloak")
