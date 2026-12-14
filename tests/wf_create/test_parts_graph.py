import json
from pathlib import Path

import pytest

from wf_create.core.graphs import check_graph
from wf_create.core.parts_graph import (
    MAX_SUGGESTED,
    SUGGEST_PROMPT,
    PartsRequest,
    Role,
    parse_parts,
    part_prompt,
    part_role,
    part_slug,
    parts_graph,
    suggest_graph,
)

OBJECT_INFO = json.loads((Path(__file__).parent / "data" / "object_info.json").read_text())


def request(*parts: str, **changes) -> PartsRequest:
    values = {
        "parts": parts or ("dress", "hat"),
        "variations": 2,
        "seed": 7,
        "prefix": "wf_create/run_1/",
        "known": ("Body", "dress", "hat", "Boots"),
    }
    return PartsRequest(**(values | changes))


def nodes_of(nodes: dict[str, dict], class_type: str) -> list[dict]:
    return [node for node in nodes.values() if node["class_type"] == class_type]


def test_parts_graph_passes_the_engine_check():
    assert check_graph(parts_graph(request()).nodes, OBJECT_INFO) == []


def test_parts_graph_loads_the_image_and_the_models_once():
    graph = parts_graph(request())

    for class_type in ("LoadImage", "UNETLoader", "CLIPLoader", "VAEEncode", "RepeatLatentBatch"):
        assert len(nodes_of(graph.nodes, class_type)) == 1
    assert len(nodes_of(graph.nodes, "KSampler")) == 2


def test_parts_graph_edits_the_whole_image_so_pose_and_place_stay():
    graph = parts_graph(request())

    (encode,) = nodes_of(graph.nodes, "VAEEncode")
    scaled = graph.nodes[encode["inputs"]["pixels"][0]]
    assert graph.nodes[scaled["inputs"]["image"][0]]["class_type"] == "LoadImage"
    (latent,) = nodes_of(graph.nodes, "RepeatLatentBatch")
    for sampler in nodes_of(graph.nodes, "KSampler"):
        assert graph.nodes[sampler["inputs"]["latent_image"][0]] is latent


def test_parts_graph_draws_every_variation_of_a_part_in_one_batch():
    graph = parts_graph(request(variations=3))

    (latent,) = nodes_of(graph.nodes, "RepeatLatentBatch")
    assert latent["inputs"]["amount"] == 3
    samplers = nodes_of(graph.nodes, "KSampler")
    assert [sampler["inputs"]["seed"] for sampler in samplers] == [7, 8]
    assert all(sampler["inputs"]["steps"] == 4 for sampler in samplers)


def test_parts_graph_names_each_part_in_its_prompt_and_saves_it_apart():
    graph = parts_graph(request())

    first, second = (node["inputs"]["text"] for node in nodes_of(graph.nodes, "CLIPTextEncode"))
    assert "Show only the dress" in first
    assert "the hat" in first
    assert "Show only the hat" in second
    saved = [graph.nodes[node]["inputs"]["filename_prefix"] for node in graph.part_nodes]
    assert saved == ["wf_create/run_1/dress", "wf_create/run_1/hat"]


def test_parts_graph_cuts_each_drawn_part_out_on_white():
    graph = parts_graph(request("wheel"))

    (crop,) = nodes_of(graph.nodes, "ImageCropToMask")
    assert crop["inputs"]["background"] == "#ffffff"
    mask = graph.nodes[crop["inputs"]["masks"][0]]
    assert mask["class_type"] == "RemoveBackground"
    assert graph.nodes[crop["inputs"]["images"][0]]["class_type"] == "VAEDecode"


@pytest.mark.parametrize(
    ("name", "role"),
    [
        ("Body", Role.BODY),
        (" base  body ", Role.BODY),
        ("Corpo", Role.BODY),
        ("Head", Role.HEAD),
        ("cabeça", Role.HEAD),
        ("Hair", Role.ITEM),
        ("Body armor", Role.ITEM),
    ],
)
def test_part_role_reads_the_name(name, role):
    assert part_role(name) == role


def test_body_prompt_takes_off_everything_and_keeps_the_pose():
    prompt = part_prompt("Body", ("Head", "Hair", "Staff"))

    assert "with the Hair, the Staff, all clothing" in prompt
    assert "anything held in the hands" in prompt
    assert "bald" in prompt
    assert "same face" in prompt
    assert "Arms, hands, legs and feet stay" in prompt


def test_head_prompt_asks_for_a_bald_head():
    assert "completely bald" in part_prompt("Head")


def test_item_prompt_removes_the_other_parts_but_not_itself():
    prompt = part_prompt("Hair", ("Body", "hair", "Hat", " "))

    assert "Show only the Hair" in prompt
    assert "Remove the Body, the Hat, any person" in prompt
    assert "the hair," not in prompt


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


def test_suggest_prompt_asks_whether_the_subject_is_a_person():
    assert SUGGEST_PROMPT.startswith("First line: PERSON")


def test_parse_parts_puts_body_head_and_hair_first_for_a_person():
    text = "PERSON\nHat\nhead\nHair\nBoots\nBase body\n"

    assert parse_parts(text) == ["Body", "Head", "Hair", "Hat", "Boots"]


def test_parse_parts_of_an_object_drops_the_kind_line_only():
    assert parse_parts("Object.\nwheels\nGlass") == ["Wheels", "Glass"]


def test_parse_parts_never_gives_an_object_a_character_body():
    names = parse_parts("OBJECT\nbody\nhandle\nHead")

    assert names == ["Main body", "Handle", "Main head"]
    assert all(part_role(name) is Role.ITEM for name in names)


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
