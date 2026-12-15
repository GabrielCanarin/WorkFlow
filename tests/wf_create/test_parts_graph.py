import json
from pathlib import Path

import pytest

from wf_create.core.graphs import check_graph
from wf_create.core.parts_graph import (
    CHECK_SIZE,
    PART_SIZE,
    PartsRequest,
    Question,
    ask_graph,
    edit_graph,
    finish_graph,
    frame_graph,
    part_slug,
    suggest_graph,
)

OBJECT_INFO = json.loads((Path(__file__).parent / "data" / "object_info.json").read_text())


def nodes_of(nodes: dict[str, dict], class_type: str) -> list[dict]:
    return [node for node in nodes.values() if node["class_type"] == class_type]


def source(nodes: dict[str, dict], node: dict, field: str) -> dict:
    return nodes[node["inputs"][field][0]]


def test_frame_graph_cuts_the_subject_out_on_white():
    graph = frame_graph("run/drafts/")

    assert check_graph(graph.nodes, OBJECT_INFO) == []
    (crop,) = nodes_of(graph.nodes, "ImageCropToMask")
    assert crop["inputs"]["width"] == crop["inputs"]["height"] == PART_SIZE
    assert crop["inputs"]["background"] == "#ffffff"
    (save,) = graph.saves
    assert graph.nodes[save]["inputs"]["filename_prefix"] == "run/drafts/source"
    assert len(graph.loads) == 1


@pytest.mark.parametrize("second", [False, True])
def test_edit_graph_draws_a_batch_from_the_prompt(second):
    graph = edit_graph("Keep only the hat.", 3, 11, "run/drafts/edit_1", "Drawing", second=second)

    assert check_graph(graph.nodes, OBJECT_INFO) == []
    (text,) = nodes_of(graph.nodes, "TextEncodeQwenImageEditPlus")
    assert text["inputs"]["prompt"] == "Keep only the hat."
    assert ("image2" in text["inputs"]) is second
    assert len(graph.loads) == (2 if second else 1)
    (latent,) = nodes_of(graph.nodes, "EmptySD3LatentImage")
    assert latent["inputs"]["batch_size"] == 3
    (sampler,) = nodes_of(graph.nodes, "KSampler")
    assert (sampler["inputs"]["seed"], sampler["inputs"]["steps"]) == (11, 4)
    # Only image 1 is a latent reference, so the mannequin guides without being copied.
    (encode,) = nodes_of(graph.nodes, "VAEEncode")
    assert encode["inputs"]["pixels"] == [graph.loads[0], 0]
    assert sum(weight for weight, _ in graph.weights.values()) == pytest.approx(1.0)


def test_ask_graph_answers_every_question_in_one_run():
    questions = (
        Question("Whole?"),
        Question("Close-up?", region=(280, 0, 400, 400)),
        Question("Same colors?", paired=True),
        Question("List them.", tokens=90),
    )

    graph = ask_graph(questions, framed=True)

    assert check_graph(graph.nodes, OBJECT_INFO) == []
    assert len(nodes_of(graph.nodes, "CLIPLoader")) == 1
    generates = [source(graph.nodes, graph.nodes[node], "source") for node in graph.answer_nodes]
    assert [g["inputs"]["prompt"] for g in generates] == [q.text for q in questions]
    assert [g["inputs"]["max_length"] for g in generates] == [8, 8, 8, 90]
    assert all(g["inputs"]["sampling_mode"] == "off" for g in generates)
    framed = source(graph.nodes, generates[0], "image")
    assert framed["class_type"] == "ImageCropToMask"
    assert framed["inputs"]["width"] == CHECK_SIZE
    crop = source(graph.nodes, generates[1], "image")
    assert (crop["class_type"], crop["inputs"]["x"], crop["inputs"]["width"]) == (
        "ImageCrop",
        280,
        400,
    )
    stitch = source(graph.nodes, generates[2], "image")
    assert stitch["class_type"] == "ImageStitch"
    left = source(graph.nodes, stitch, "image1")
    assert left["inputs"]["image"] == [graph.reference_node, 0]


def test_ask_graph_without_framing_or_pairs_reads_the_image_as_is():
    graph = ask_graph((Question("What is it?", tokens=24),), framed=False)

    assert check_graph(graph.nodes, OBJECT_INFO) == []
    assert graph.reference_node is None
    assert nodes_of(graph.nodes, "RemoveBackground") == []
    (generate,) = nodes_of(graph.nodes, "TextGenerate")
    assert generate["inputs"]["image"] == [graph.image_node, 0]


def test_ask_graph_needs_a_question():
    with pytest.raises(ValueError, match="at least one question"):
        ask_graph((), framed=False)


def test_finish_graph_frames_each_drawing_under_the_part_name():
    graph = finish_graph(2, "run/hat")

    assert check_graph(graph.nodes, OBJECT_INFO) == []
    assert len(graph.loads) == len(graph.saves) == 2
    assert len(nodes_of(graph.nodes, "LoadBackgroundRemovalModel")) == 1
    assert {graph.nodes[s]["inputs"]["filename_prefix"] for s in graph.saves} == {"run/hat"}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"parts": ()}, "at least one part"),
        ({"parts": ("  ",)}, "name"),
        ({"variations": 0}, "Variations"),
        ({"variations": 9}, "Variations"),
    ],
)
def test_parts_request_rejects_bad_values(changes, message):
    values = {"parts": ("hat",), "variations": 2, "seed": 1, "prefix": "p/"}

    with pytest.raises(ValueError, match=message):
        PartsRequest(**(values | changes))


def test_suggest_graph_asks_the_vision_model_without_sampling():
    graph = suggest_graph()

    assert check_graph(graph.nodes, OBJECT_INFO) == []
    (generate,) = nodes_of(graph.nodes, "TextGenerate")
    assert generate["inputs"]["sampling_mode"] == "off"
    assert graph.nodes[graph.text_node]["class_type"] == "PreviewAny"


@pytest.mark.parametrize(
    ("name", "slug"), [("Lantern Glass", "lantern_glass"), (" Hat! ", "hat"), ("??", "part")]
)
def test_part_slug_is_a_safe_file_name(name, slug):
    assert part_slug(name) == slug
