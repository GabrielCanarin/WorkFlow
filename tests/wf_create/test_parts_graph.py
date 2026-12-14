import json
from pathlib import Path

import pytest

from wf_create.core.graphs import check_graph
from wf_create.core.parts_graph import (
    MAX_SUGGESTED,
    PartSpec,
    PartsRequest,
    parse_parts,
    part_slug,
    parts_graph,
    suggest_graph,
)

OBJECT_INFO = json.loads((Path(__file__).parent / "data" / "object_info.json").read_text())


def request(*parts: PartSpec, **changes) -> PartsRequest:
    values = {
        "parts": parts or (PartSpec("dress"), PartSpec("hat", ((10, 20), (30, 40)))),
        "variations": 2,
        "seed": 7,
        "prefix": "wf_create/run_1/",
    }
    return PartsRequest(**(values | changes))


def nodes_of(nodes: dict[str, dict], class_type: str) -> list[dict]:
    return [node for node in nodes.values() if node["class_type"] == class_type]


def test_parts_graph_passes_the_engine_check():
    assert check_graph(parts_graph(request()).nodes, OBJECT_INFO) == []


def test_parts_graph_loads_the_image_and_the_models_once():
    graph = parts_graph(request())

    for class_type in ("LoadImage", "CheckpointLoaderSimple", "UNETLoader", "CLIPLoader"):
        assert len(nodes_of(graph.nodes, class_type)) == 1
    assert len(nodes_of(graph.nodes, "SAM3_Detect")) == 2


def test_parts_graph_finds_a_named_part_by_text_and_a_marked_part_by_points():
    graph = parts_graph(request())

    by_name, by_points = nodes_of(graph.nodes, "SAM3_Detect")
    text = graph.nodes[by_name["inputs"]["conditioning"][0]]
    assert text["inputs"]["text"] == "dress"
    assert by_name["inputs"]["refine_iterations"] == 2
    assert "positive_coords" not in by_name["inputs"]
    assert "conditioning" not in by_points["inputs"]
    assert by_points["inputs"]["refine_iterations"] == 0
    assert json.loads(by_points["inputs"]["positive_coords"]) == [
        {"x": 10, "y": 20},
        {"x": 30, "y": 40},
    ]


def test_parts_graph_draws_every_variation_of_a_part_in_one_batch():
    graph = parts_graph(request(variations=3))

    latents = nodes_of(graph.nodes, "EmptyFlux2LatentImage")
    assert [latent["inputs"]["batch_size"] for latent in latents] == [3, 3]
    samplers = nodes_of(graph.nodes, "KSampler")
    assert [sampler["inputs"]["seed"] for sampler in samplers] == [7, 8]
    assert all(sampler["inputs"]["steps"] == 4 for sampler in samplers)


def test_parts_graph_names_each_part_in_its_prompt_and_saves_it_apart():
    graph = parts_graph(request())

    prompts = [
        node["inputs"]["text"]
        for node in nodes_of(graph.nodes, "CLIPTextEncode")
        if len(node["inputs"]["text"]) > 20
    ]
    assert "the dress" in prompts[0]
    assert "the hat" in prompts[1]
    saved = [graph.nodes[node]["inputs"]["filename_prefix"] for node in graph.part_nodes]
    assert saved == ["wf_create/run_1/dress", "wf_create/run_1/hat"]


def test_parts_graph_cuts_the_part_out_on_white_before_redrawing_it():
    graph = parts_graph(request(PartSpec("wheel")))

    (crop,) = nodes_of(graph.nodes, "ImageCropToMask")
    assert crop["inputs"]["background"] == "#ffffff"
    (encode,) = nodes_of(graph.nodes, "VAEEncode")
    crop_id = next(key for key, node in graph.nodes.items() if node is crop)
    assert encode["inputs"]["pixels"] == [crop_id, 0]


def test_parts_graph_progress_weights_add_up_to_one():
    weights = parts_graph(request()).weights

    assert sum(weight for weight, _ in weights.values()) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"parts": ()}, "at least one part"),
        ({"parts": (PartSpec("  "),)}, "name"),
        ({"variations": 0}, "Variations"),
        ({"variations": 9}, "Variations"),
    ],
)
def test_parts_request_rejects_bad_values(changes, message):
    values = {"parts": (PartSpec("hat"),), "variations": 2, "seed": 1, "prefix": "p/"}

    with pytest.raises(ValueError, match=message):
        PartsRequest(**(values | changes))


def test_suggest_graph_asks_the_vision_model_without_sampling():
    graph = suggest_graph()

    assert check_graph(graph.nodes, OBJECT_INFO) == []
    (generate,) = nodes_of(graph.nodes, "TextGenerate")
    assert generate["inputs"]["sampling_mode"] == "off"
    assert graph.nodes[graph.text_node]["class_type"] == "PreviewAny"


def test_parse_parts_keeps_short_unique_names_in_order():
    text = "1. Hat\n- Cloak\n\n* hat\nBoots.\nStaff\n"

    assert parse_parts(text) == ["Hat", "Cloak", "Boots", "Staff"]


def test_parse_parts_caps_the_list_and_drops_long_lines():
    lines = [f"part {index}" for index in range(20)] + ["x" * 80]

    parts = parse_parts("\n".join(lines))

    assert len(parts) == MAX_SUGGESTED
    assert all(len(part) < 40 for part in parts)


def test_parse_parts_of_nothing_is_empty():
    assert parse_parts(None) == []
    assert parse_parts("") == []


@pytest.mark.parametrize(
    ("name", "slug"), [("Lantern Glass", "lantern_glass"), (" Hat! ", "hat"), ("??", "part")]
)
def test_part_slug_is_a_safe_file_name(name, slug):
    assert part_slug(name) == slug
