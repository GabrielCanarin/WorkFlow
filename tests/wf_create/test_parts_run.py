import itertools

import pytest
from fake_comfy import PROMPT_ID, event
from png_files import centered, png_bytes

from wf_create.core.part_prompts import Kind, Subject
from wf_create.core.parts_graph import PartsRequest, suggest_graph
from wf_create.runtime.comfy import ComfyClient
from wf_create.runtime.generation import GenerationCancelled, GenerationError
from wf_create.runtime.parts import DRAFT_FOLDER, run_parts, run_suggest

WITCH = Subject("witch", Kind.PERSON)
GOOD = png_bytes(16, 16, centered())


@pytest.fixture
def files(tmp_path):
    image = tmp_path / "witch.png"
    image.write_bytes(GOOD)
    body = tmp_path / "base_body.png"
    body.write_bytes(GOOD)
    return image, body


class Engine:
    # Answers each queued graph: one file per image a SaveImage would write, one answer per
    # question by the first rule whose words the question holds (NO by default, so it passes).
    def __init__(self, fake_comfy, answers: dict[str, str] | None = None) -> None:
        self.fake_comfy = fake_comfy
        self.answers = answers or {}
        self.numbers = itertools.count()
        fake_comfy.script = [event("execution_success", prompt_id=PROMPT_ID)]
        fake_comfy.respond = self.respond

    def respond(self, nodes: dict[str, dict]) -> dict:
        outputs = {}
        for node_id, node in nodes.items():
            if node["class_type"] == "SaveImage":
                prefix = node["inputs"]["filename_prefix"]
                folder, _, name = prefix.rpartition("/")
                count = self._batch(nodes, node)
                outputs[node_id] = {
                    "images": [
                        self.fake_comfy.write_output(
                            f"{name}_{next(self.numbers)}.png", GOOD, folder
                        )
                        for _ in range(count)
                    ]
                }
            elif node["class_type"] == "PreviewAny":
                question = nodes[node["inputs"]["source"][0]]["inputs"]["prompt"]
                answer = next((a for words, a in self.answers.items() if words in question), None)
                if answer is None:
                    answer = "YES" if "same colors" in question else "NO"
                outputs[node_id] = {"text": [answer]}
        return {"outputs": outputs, "status": {"status_str": "success", "completed": True}}

    @staticmethod
    def _batch(nodes: dict[str, dict], save: dict) -> int:
        # SaveImage <- VAEDecode <- KSampler <- EmptySD3LatentImage, for a drawing.
        decoded = nodes[save["inputs"]["images"][0]]
        if decoded["class_type"] != "VAEDecode":
            return 1
        sampler = nodes[decoded["inputs"]["samples"][0]]
        return nodes[sampler["inputs"]["latent_image"][0]]["inputs"]["batch_size"]


def run(fake_comfy, request, files, reports=None, cancelled=lambda: False):
    image, body = files
    return run_parts(
        ComfyClient(fake_comfy.port),
        request,
        image,
        body,
        fake_comfy.output_root,
        (lambda f, m: reports.append((round(f, 3), m)))
        if reports is not None
        else lambda f, m: None,
        cancelled,
        poll_seconds=0.01,
    )


def queued(fake_comfy, class_type: str) -> list[dict]:
    return [
        node
        for body in fake_comfy.prompts
        for node in body["prompt"].values()
        if node["class_type"] == class_type
    ]


def test_run_parts_draws_checks_and_frames_every_variation(fake_comfy, files):
    Engine(fake_comfy, {"this character wears": "hat, boots"})
    request = PartsRequest(("Hat",), 2, 5, "run/", ("Hat", "Boots"), WITCH)
    reports: list[tuple[float, str]] = []

    result = run(fake_comfy, request, files, reports)

    (images,) = result
    assert [path.parent for path in images] == [fake_comfy.output_root / "run"] * 2
    assert all(path.name.startswith("hat_") for path in images)
    (edit,) = queued(fake_comfy, "TextEncodeQwenImageEditPlus")
    assert "Erase the body and the boots." in edit["inputs"]["prompt"]
    drafts = [
        node["inputs"]["filename_prefix"]
        for node in queued(fake_comfy, "SaveImage")
        if DRAFT_FOLDER in node["inputs"]["filename_prefix"]
    ]
    assert drafts == [f"run/{DRAFT_FOLDER}source", f"run/{DRAFT_FOLDER}edit_1"]
    assert fake_comfy.uploads[0]["filename"] == "witch.png"
    assert reports[0] == (0.0, "Reading the image")
    assert reports[-1] == (1.0, "Done")
    assert [f for f, _ in reports] == sorted(f for f, _ in reports)
    # The bar moves with each batch, not only when a part is done.
    assert any(0.2 < f < 0.95 and m.startswith("Drawing") for f, m in reports)


def test_run_parts_draws_all_parts_in_one_graph(fake_comfy, files):
    Engine(fake_comfy)
    request = PartsRequest(("Hat", "Dress", "Hat"), 2, 5, "run/", ("Hat", "Dress"), WITCH)

    hat, dress, other_hat = run(fake_comfy, request, files)

    assert [len(images) for images in (hat, dress, other_hat)] == [2, 2, 2]
    assert dress[0].name.startswith("dress_")
    assert len(set(hat + other_hat)) == 4
    drawing_graphs = [
        body
        for body in fake_comfy.prompts
        if any(n["class_type"] == "KSampler" for n in body["prompt"].values())
    ]
    assert len(drawing_graphs) == 1


def test_run_parts_sends_the_mannequin_for_a_person_body(fake_comfy, files):
    Engine(fake_comfy)
    request = PartsRequest(("Body",), 1, 5, "run/", ("Body",), WITCH)

    run(fake_comfy, request, files)

    names = [upload["filename"] for upload in fake_comfy.uploads]
    assert "base_body.png" in names
    (edit,) = queued(fake_comfy, "TextEncodeQwenImageEditPlus")
    assert "image2" in edit["inputs"]


def test_run_parts_asks_the_subject_when_the_card_has_none(fake_comfy, files):
    Engine(fake_comfy, {"main subject": "old lantern | OBJECT"})
    request = PartsRequest(("Handle",), 1, 5, "run/", ("Handle", "Glass"))

    run(fake_comfy, request, files)

    (edit,) = queued(fake_comfy, "TextEncodeQwenImageEditPlus")
    assert edit["inputs"]["prompt"].startswith("Image 1 shows an old lantern. Take it apart")


def test_run_parts_stops_when_cancelled(fake_comfy, files):
    Engine(fake_comfy)
    request = PartsRequest(("Hat",), 1, 5, "run/", ("Hat",), WITCH)

    with pytest.raises(GenerationCancelled):
        run(fake_comfy, request, files, cancelled=lambda: True)

    assert fake_comfy.prompts == []


def test_run_parts_fails_when_the_engine_saves_nothing(fake_comfy, files):
    Engine(fake_comfy)
    fake_comfy.respond = lambda nodes: {
        "outputs": {},
        "status": {"status_str": "success", "completed": True},
    }
    request = PartsRequest(("Hat",), 1, 5, "run/", ("Hat",), WITCH)

    with pytest.raises(GenerationError, match="framed subject"):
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
