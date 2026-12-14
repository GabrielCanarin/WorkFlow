import json
from pathlib import Path

import pytest

from wf_create.core.graphs import check_graph
from wf_create.core.part_prompts import Kind, Subject
from wf_create.core.parts_graph import (
    CHECK_FOLDER,
    CHECK_SIZE,
    PartsRequest,
    part_slug,
    parts_graph,
    suggest_graph,
)

OBJECT_INFO = json.loads((Path(__file__).parent / "data" / "object_info.json").read_text())
WITCH = Subject("witch", Kind.PERSON)
CAR = Subject("car", Kind.OBJECT)


def request(*parts: str, **changes) -> PartsRequest:
    values = {
        "parts": parts or ("dress", "hat"),
        "variations": 2,
        "seed": 7,
        "prefix": "wf_create/run_1/",
        "known": ("Body", "dress", "hat", "Boots"),
        "subject": WITCH,
    }
    return PartsRequest(**(values | changes))


def nodes_of(nodes: dict[str, dict], class_type: str) -> list[dict]:
    return [node for node in nodes.values() if node["class_type"] == class_type]


def source(graph, node: dict, field: str) -> dict:
    return graph.nodes[node["inputs"][field][0]]


@pytest.mark.parametrize("parts", [("dress", "hat"), ("Body", "hat")])
def test_parts_graph_passes_the_engine_check(parts):
    assert check_graph(parts_graph(request(*parts)).nodes, OBJECT_INFO) == []


def test_parts_graph_loads_the_image_and_the_models_once():
    graph = parts_graph(request(subject=CAR))

    for class_type in ("UNETLoader", "CLIPLoader", "VAELoader", "VAEEncode", "CFGNorm"):
        assert len(nodes_of(graph.nodes, class_type)) == 1
    assert nodes_of(graph.nodes, "LoadImage") == [graph.nodes[graph.image_node]]
    assert graph.body_node is None
    assert len(nodes_of(graph.nodes, "KSampler")) == 2


def test_parts_graph_references_the_subject_cut_out_on_white():
    graph = parts_graph(request(subject=CAR))

    (encode,) = nodes_of(graph.nodes, "VAEEncode")
    subject = source(graph, encode, "pixels")
    assert subject["class_type"] == "ImageCropToMask"
    assert subject["inputs"]["background"] == "#ffffff"
    assert subject["inputs"]["images"] == [graph.image_node, 0]
    for prompt in nodes_of(graph.nodes, "TextEncodeQwenImageEditPlus"):
        assert source(graph, prompt, "image1") is subject
        assert "vae" not in prompt["inputs"]


def test_parts_graph_draws_every_variation_of_a_part_in_one_batch():
    graph = parts_graph(request(variations=3, subject=CAR))

    samplers = nodes_of(graph.nodes, "KSampler")
    assert [source(graph, s, "latent_image")["inputs"]["batch_size"] for s in samplers] == [3, 3]
    assert [sampler["inputs"]["seed"] for sampler in samplers] == [7, 8]
    assert all(sampler["inputs"]["steps"] == 4 for sampler in samplers)


def test_parts_graph_draws_its_own_count_per_part_when_given():
    graph = parts_graph(request(counts=(1, 2), subject=CAR))

    latents = nodes_of(graph.nodes, "EmptySD3LatentImage")
    assert [latent["inputs"]["batch_size"] for latent in latents] == [1, 2]


def test_parts_graph_names_each_part_in_its_prompt_and_saves_it_apart():
    graph = parts_graph(request())

    first, second = (
        n["inputs"]["prompt"]
        for n in nodes_of(graph.nodes, "TextEncodeQwenImageEditPlus")
        if "Draw only" in n["inputs"]["prompt"]
    )
    assert "Draw only its dress" in first
    assert "(hat, Boots)" in first
    assert "Draw only its hat" in second
    saved = [graph.nodes[node]["inputs"]["filename_prefix"] for node in graph.part_nodes]
    assert saved == ["wf_create/run_1/dress", "wf_create/run_1/hat"]


def test_parts_graph_saves_a_tiny_raw_copy_for_the_checks():
    graph = parts_graph(request("wheel", subject=CAR))

    (check,) = (graph.nodes[node] for node in graph.check_nodes)
    assert check["inputs"]["filename_prefix"] == f"wf_create/run_1/{CHECK_FOLDER}wheel"
    small = source(graph, check, "images")
    assert small["inputs"]["width"] == small["inputs"]["height"] == CHECK_SIZE
    assert source(graph, small, "image")["class_type"] == "VAEDecode"


def test_parts_graph_frames_each_drawn_part_on_white():
    graph = parts_graph(request("wheel", subject=CAR))

    (part,) = (graph.nodes[node] for node in graph.part_nodes)
    framed = source(graph, part, "images")
    assert framed["class_type"] == "ImageCropToMask"
    assert source(graph, framed, "masks")["class_type"] == "RemoveBackground"
    assert source(graph, framed, "images")["class_type"] == "VAEDecode"


def test_parts_graph_shows_the_mannequin_only_to_a_person_body():
    graph = parts_graph(request("Body", "hat"))

    body, hat, *cleanups = nodes_of(graph.nodes, "TextEncodeQwenImageEditPlus")
    assert body["inputs"]["image2"] == [graph.body_node, 0]
    assert "image2" not in hat["inputs"]
    assert all("image2" not in cleanup["inputs"] for cleanup in cleanups)
    assert graph.nodes[graph.body_node]["class_type"] == "LoadImage"


def test_parts_graph_guesses_the_subject_from_the_rows_when_unknown():
    graph = parts_graph(request("Body", subject=None))

    assert graph.body_node is not None


def test_parts_graph_progress_weights_add_up_to_one():
    weights = parts_graph(request()).weights

    assert sum(weight for weight, _ in weights.values()) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"parts": ()}, "at least one part"),
        ({"parts": ("  ",)}, "name"),
        ({"variations": 0}, "Variations"),
        ({"variations": 9}, "Variations"),
        ({"counts": (1, 2)}, "2 counts for 1 parts"),
        ({"counts": (0,)}, "Each count"),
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


def test_parts_graph_cleans_each_worn_variation_on_its_own():
    graph = parts_graph(request("dress"))

    (part,) = (graph.nodes[node] for node in graph.part_nodes)
    (check,) = (graph.nodes[node] for node in graph.check_nodes)
    joined = source(graph, source(graph, part, "images"), "images")
    assert joined["class_type"] == "ImageBatch"
    assert source(graph, source(graph, check, "images"), "image") is joined
    splits = nodes_of(graph.nodes, "ImageFromBatch")
    assert [split["inputs"]["batch_index"] for split in splits] == [0, 1]
    drawn = {split["inputs"]["image"][0] for split in splits}
    assert [graph.nodes[node]["class_type"] for node in drawn] == ["VAEDecode"]
    cleanups = [
        n
        for n in nodes_of(graph.nodes, "TextEncodeQwenImageEditPlus")
        if n["inputs"]["prompt"].startswith("Image 1 shows a dress on an invisible witch")
    ]
    assert [source(graph, n, "image1") for n in cleanups] == splits
    assert check_graph(graph.nodes, OBJECT_INFO) == []


@pytest.mark.parametrize(("part", "subject"), [("Body", WITCH), ("Hair", WITCH), ("wheel", CAR)])
def test_parts_graph_cleans_only_worn_items(part, subject):
    graph = parts_graph(request(part, subject=subject))

    assert nodes_of(graph.nodes, "ImageFromBatch") == []
    assert len(nodes_of(graph.nodes, "KSampler")) == 1
