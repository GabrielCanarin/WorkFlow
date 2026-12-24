import itertools
import json
from pathlib import Path

import pytest

from wf_create.core.graphs import check_graph
from wf_create.core.texture_graph import ENGINE_MAPS, MapKind, TextureRequest, texture_graph

OBJECT_INFO = json.loads((Path(__file__).parent / "data" / "object_info.json").read_text())
ALL_MAPS = ENGINE_MAPS
SUBSETS = [
    frozenset(subset)
    for size in range(1, len(ENGINE_MAPS) + 1)
    for subset in itertools.combinations(sorted(ENGINE_MAPS), size)
]


def request(**changes) -> TextureRequest:
    values = {"maps": ALL_MAPS, "size": 2048, "seed": 11, "prefix": "wf_create/tex_1/"}
    return TextureRequest(**(values | changes))


def nodes_of(nodes: dict[str, dict], class_type: str) -> list[dict]:
    return [node for node in nodes.values() if node["class_type"] == class_type]


@pytest.mark.parametrize("maps", SUBSETS, ids=lambda maps: "+".join(sorted(maps)))
def test_graph_passes_the_engine_check_for_every_map_choice(maps):
    graph = texture_graph(request(maps=maps))

    assert check_graph(graph.nodes, OBJECT_INFO) == []
    assert set(graph.map_nodes) == maps


def test_ao_alone_never_loads_the_image_model():
    graph = texture_graph(request(maps=frozenset({MapKind.AO})))

    assert nodes_of(graph.nodes, "UNETLoader") == []
    assert nodes_of(graph.nodes, "LoadImage") == []
    assert len(nodes_of(graph.nodes, "BakeAmbientOcclusion")) == 1


def test_color_alone_skips_the_metal_and_roughness_sampler():
    graph = texture_graph(request(maps=frozenset({MapKind.COLOR})))

    (sampler,) = nodes_of(graph.nodes, "KSampler")
    assert sampler["inputs"]["steps"] == 4
    assert nodes_of(graph.nodes, "SplitImageChannels") == []


def test_metal_without_roughness_saves_only_the_blue_channel():
    graph = texture_graph(request(maps=frozenset({MapKind.METAL})))

    saved = graph.nodes[graph.map_nodes[MapKind.METAL]]
    assert saved["inputs"]["images"][1] == 2
    assert len(nodes_of(graph.nodes, "SaveImage")) == 1


@pytest.mark.parametrize("size", [1024, 2048, 4096])
def test_texture_size_reaches_the_unwrap_and_every_bake(size):
    graph = texture_graph(request(size=size))

    bakes = nodes_of(graph.nodes, "BakeTextureFromViews") + nodes_of(
        graph.nodes, "BakeAmbientOcclusion"
    )
    assert nodes_of(graph.nodes, "UnwrapMesh")[0]["inputs"]["resolution"] == size
    assert {bake["inputs"]["resolution"] for bake in bakes} == {size}


def test_graph_saves_the_unwrapped_mesh_and_maps_with_the_prefix():
    graph = texture_graph(request())

    saved_mesh = graph.nodes[graph.mesh_node]
    assert saved_mesh["class_type"] == "SaveGLB"
    assert saved_mesh["inputs"]["filename_prefix"] == "wf_create/tex_1/_mesh"
    prefixes = {graph.nodes[node]["inputs"]["filename_prefix"] for node in graph.map_nodes.values()}
    assert prefixes == {
        "wf_create/tex_1/_color",
        "wf_create/tex_1/_metal",
        "wf_create/tex_1/_roughness",
        "wf_create/tex_1/_ao",
    }


def test_weights_cover_existing_nodes_and_sum_to_one():
    graph = texture_graph(request())

    assert set(graph.weights) <= set(graph.nodes)
    assert sum(weight for weight, _ in graph.weights.values()) == pytest.approx(1.0)


def test_request_without_maps_is_refused():
    with pytest.raises(ValueError, match="at least one map"):
        request(maps=frozenset())


def test_request_with_an_odd_size_is_refused():
    with pytest.raises(ValueError, match="size"):
        request(size=3000)


def test_a_mesh_that_keeps_its_uv_is_not_unwrapped_or_saved():
    graph = texture_graph(request(unwrap=False))

    assert check_graph(graph.nodes, OBJECT_INFO) == []
    assert nodes_of(graph.nodes, "UnwrapMesh") == []
    assert nodes_of(graph.nodes, "SaveGLB") == []
    assert graph.mesh_node is None


def test_request_with_a_normal_map_is_refused():
    with pytest.raises(ValueError, match="normal map"):
        TextureRequest(frozenset({MapKind.COLOR, MapKind.NORMAL}), 1024, 1, "run/")
