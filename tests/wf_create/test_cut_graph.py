import json
from dataclasses import astuple
from pathlib import Path

import pytest

from wf_create.core.cut_graph import SMALL, CutSpec, cover_graph, cut_graph, locate_graph
from wf_create.core.graphs import check_graph
from wf_create.core.parts_graph import ITEM_SIZE

OBJECT_INFO = json.loads((Path(__file__).parent / "data" / "object_info.json").read_text())
_WHITE = 0xFFFFFF


def nodes_of(nodes: dict[str, dict], class_type: str) -> list[dict]:
    return [node for node in nodes.values() if node["class_type"] == class_type]


def source(nodes: dict[str, dict], node: dict, field: str) -> dict:
    return nodes[node["inputs"][field][0]]


def prefixes(nodes: dict[str, dict], saves) -> list[str]:
    return [nodes[save]["inputs"]["filename_prefix"] for save in saves]


def test_locate_graph_marks_the_best_copy_and_every_copy_of_each_name():
    graph = locate_graph(["Hood", "Side mirror"], "run/drafts/")

    assert check_graph(graph.nodes, OBJECT_INFO) == []
    assert len(nodes_of(graph.nodes, "CheckpointLoaderSimple")) == 1
    texts = [node["inputs"]["text"] for node in nodes_of(graph.nodes, "CLIPTextEncode")]
    assert texts == ["hood", "hood:8", "side mirror", "side mirror:8"]
    detects = nodes_of(graph.nodes, "SAM3_Detect")
    assert all(source(graph.nodes, d, "image") is graph.nodes[graph.image_node] for d in detects)
    assert [prefixes(graph.nodes, saves) for saves in graph.saves] == [
        [f"run/drafts/find_0_{name}" for name in ("one", "all", "one_small", "all_small")],
        [f"run/drafts/find_1_{name}" for name in ("one", "all", "one_small", "all_small")],
    ]
    small = source(graph.nodes, graph.nodes[graph.saves[0][2]], "images")
    assert (small["class_type"], small["inputs"]["width"]) == ("ImageScale", SMALL)
    assert sum(weight for weight, _ in graph.weights.values()) == pytest.approx(1.0)


def test_locate_graph_saves_what_every_copy_of_every_part_covers():
    graph = locate_graph(["Wheels", "Windows"], "p/")

    shell = graph.nodes[graph.shell]
    assert shell["inputs"]["filename_prefix"] == "p/find_shell"
    grown = source(graph.nodes, source(graph.nodes, shell, "images"), "mask")
    assert (grown["class_type"], grown["inputs"]["expand"] > 0) == ("GrowMask", True)
    joined = source(graph.nodes, grown, "mask")
    assert (joined["class_type"], joined["inputs"]["operation"]) == ("MaskComposite", "or")


def test_locate_graph_keeps_the_marks_sam_reads_out_of_a_name():
    graph = locate_graph(["Belt, (old): 2"], "p/")

    texts = [node["inputs"]["text"] for node in nodes_of(graph.nodes, "CLIPTextEncode")]
    assert texts == ["belt old 2", "belt old 2:8"]


def test_locate_graph_needs_a_name():
    with pytest.raises(ValueError, match="at least one part"):
        locate_graph([], "p/")


def test_cut_graph_cuts_a_part_out_of_its_close_up_with_a_sharp_and_a_rough_outline():
    graph = cut_graph([CutSpec("Hood", (100, 60, 300), 2, "run/drafts/cut_1")])

    assert check_graph(graph.nodes, OBJECT_INFO) == []
    # The close-up comes from the sharper frame, twice the size of the one the masks were made on.
    frame_crop, *mask_crops = nodes_of(graph.nodes, "ImageCrop")
    assert source(graph.nodes, frame_crop, "image") is graph.nodes[graph.frame_node]
    assert [frame_crop["inputs"][key] for key in ("x", "y", "width", "height")] == [
        200,
        120,
        600,
        600,
    ]
    assert [[c["inputs"][key] for key in ("x", "y", "width")] for c in mask_crops] == [
        [100, 60, 300]
    ] * 3
    ((own, *others),) = graph.loads
    assert [source(graph.nodes, crop, "image") for crop in mask_crops] == [
        graph.nodes[node] for node in (own, *others)
    ]
    detects = nodes_of(graph.nodes, "SAM3_Detect")
    asked = [
        (source(graph.nodes, d, "conditioning")["inputs"]["text"], d["inputs"]["threshold"])
        for d in detects
    ]
    assert asked == [("hood", 0.4), ("skin", 0.8)]
    ((sharp, rough),) = graph.saves
    assert prefixes(graph.nodes, [*astuple(sharp), *astuple(rough)]) == [
        "run/drafts/cut_1_sharp",
        "run/drafts/cut_1_sharp_mask",
        "run/drafts/cut_1_sharp_small",
        "run/drafts/cut_1_sharp_own",
        "run/drafts/cut_1_rough",
        "run/drafts/cut_1_rough_mask",
        "run/drafts/cut_1_rough_small",
        "run/drafts/cut_1_rough_own",
    ]
    pasted = source(graph.nodes, graph.nodes[sharp.picture], "images")
    assert pasted["class_type"] == "ImageCompositeMasked"
    paper = source(graph.nodes, pasted, "destination")
    assert (paper["inputs"]["color"], paper["inputs"]["width"]) == (_WHITE, ITEM_SIZE)
    # The cut-out again at the masks' size, for the code to read how bright each piece is.
    small = source(graph.nodes, graph.nodes[sharp.small], "images")
    assert (small["class_type"], small["inputs"]["width"]) == ("ImageScale", SMALL)
    assert source(graph.nodes, small, "image") is pasted
    # The part once more with the soft edge of its outline, which the cut-out goes without.
    own = source(graph.nodes, graph.nodes[sharp.own], "images")
    assert source(graph.nodes, own, "destination") is paper
    edge = source(graph.nodes, own, "mask")
    assert (edge["class_type"], edge["inputs"]["expand"]) == ("GrowMask", 3)
    assert source(graph.nodes, edge, "mask") is source(graph.nodes, pasted, "mask")
    # And the close-up before the cut, to read where something else touches the part.
    (close_up,) = graph.close_ups
    assert prefixes(graph.nodes, [close_up]) == ["run/drafts/cut_1_close_up"]
    small = source(graph.nodes, graph.nodes[close_up], "images")
    assert (small["class_type"], small["inputs"]["width"]) == ("ImageScale", SMALL)
    assert source(graph.nodes, small, "image") is source(graph.nodes, pasted, "source")


def test_cut_graph_of_a_part_in_pieces_asks_sam_for_every_piece_on_the_close_up():
    graph = cut_graph([CutSpec("Blade", (0, 0, 512), 0, "p/c", every=True)])

    detects = nodes_of(graph.nodes, "SAM3_Detect")
    asked = [source(graph.nodes, d, "conditioning")["inputs"]["text"] for d in detects]
    assert asked == ["blade:8", "skin"]


def test_cut_graph_takes_the_other_parts_and_the_skin_off_each_outline():
    graph = cut_graph([CutSpec("Hood", (0, 0, 512), 1, "p/c")])

    takes = [
        source(graph.nodes, node, "source")
        for node in nodes_of(graph.nodes, "MaskComposite")
        if node["inputs"]["operation"] == "subtract"
    ]
    skin = nodes_of(graph.nodes, "SAM3_Detect")[1]
    assert takes.count(skin) == 2
    assert len(takes) == 4


def test_cut_graph_of_a_part_alone_loads_only_its_mask_and_one_model():
    graph = cut_graph(
        [CutSpec("Hat", (0, 0, 512), 0, "p/a"), CutSpec("Staff", (10, 10, 400), 0, "p/b")]
    )

    assert check_graph(graph.nodes, OBJECT_INFO) == []
    assert [len(loads) for loads in graph.loads] == [1, 1]
    assert len(nodes_of(graph.nodes, "CheckpointLoaderSimple")) == 1
    assert len(nodes_of(graph.nodes, "LoadImage")) == 3


def test_cut_graph_needs_a_cut():
    with pytest.raises(ValueError, match="at least one part"):
        cut_graph([])


def test_cover_graph_paints_white_over_what_the_mask_of_each_cut_out_marks():
    graph = cover_graph(["run/drafts/cut_1_covered", "run/drafts/cut_3_covered"])

    assert check_graph(graph.nodes, OBJECT_INFO) == []
    assert prefixes(graph.nodes, graph.saves) == [
        "run/drafts/cut_1_covered",
        "run/drafts/cut_3_covered",
    ]
    (picture, cover), _ = graph.loads
    pasted = source(graph.nodes, graph.nodes[graph.saves[0]], "images")
    assert pasted["class_type"] == "ImageCompositeMasked"
    assert source(graph.nodes, pasted, "destination") is graph.nodes[picture]
    paper = source(graph.nodes, pasted, "source")
    assert (paper["inputs"]["color"], paper["inputs"]["width"]) == (_WHITE, ITEM_SIZE)
    # The small mask is enlarged to the cut-out's size without blurring its edge.
    mask = source(graph.nodes, pasted, "mask")
    scaled = source(graph.nodes, mask, "image")
    assert (scaled["inputs"]["upscale_method"], scaled["inputs"]["width"]) == (
        "nearest-exact",
        ITEM_SIZE,
    )
    assert source(graph.nodes, scaled, "image") is graph.nodes[cover]
    assert sum(weight for weight, _ in graph.weights.values()) == pytest.approx(1.0)


def test_cover_graph_needs_a_cut_out():
    with pytest.raises(ValueError, match="at least one cut-out"):
        cover_graph([])
