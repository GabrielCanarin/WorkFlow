import pytest
from test_graphs import OBJECT_INFO, node_id, nodes_of, only, request

from wf_create.core.graphs import REFINED_FACE_CAP, check_graph
from wf_create.core.profiles import Profile
from wf_create.core.refine import refine_graph

WINDOWS = "\\"


@pytest.mark.parametrize("profile", list(Profile))
@pytest.mark.parametrize("remove_background", [True, False])
def test_refine_graph_passes_the_engine_check(profile, remove_background):
    graph = refine_graph(request(profile=profile, remove_background=remove_background), WINDOWS)

    assert check_graph(graph.nodes, OBJECT_INFO) == []
    assert graph.nodes[graph.mesh_node]["class_type"] == "SaveGLB"
    assert sum(weight for weight, _ in graph.weights.values()) == pytest.approx(1.0)


def test_refine_graph_leaves_the_image_and_mesh_names_to_the_upload():
    graph = refine_graph(request(), WINDOWS)

    assert only(graph.nodes, "LoadImage")["inputs"]["image"] == ""
    assert only(graph.nodes, "Load3DAdvanced")["inputs"]["model_file"] == ""


@pytest.mark.parametrize(
    ("profile", "resolution", "transformers", "dtype"),
    [
        (Profile.LIGHT, "512", 1, "default"),
        (Profile.STANDARD, "1024", 2, "fp8_e4m3fn"),
        (Profile.STRONG, "1024", 2, "fp8_e4m3fn"),
    ],
)
def test_hi3d_resolution_and_precision_follow_the_profile(profile, resolution, transformers, dtype):
    graph = refine_graph(request(profile=profile), WINDOWS)

    refine = only(graph.nodes, "Hi3DRefineMesh")["inputs"]
    loaders = nodes_of(graph.nodes, "Hi3DTransformerLoader")
    assert refine["resolution"] == resolution
    assert refine["target_faces"] == REFINED_FACE_CAP
    assert len(loaders) == transformers
    assert {loader["inputs"]["weight_dtype"] for loader in loaders} == {dtype}
    assert ("transformer_1024" in refine) is (transformers == 2)


@pytest.mark.parametrize(
    ("profile", "grid"), [(Profile.LIGHT, 512), (Profile.STANDARD, 1024), (Profile.STRONG, 1024)]
)
def test_refined_mesh_is_closed_on_its_own_grid_then_decimated_to_the_cap(profile, grid):
    graph = refine_graph(request(profile=profile), WINDOWS)

    close = only(graph.nodes, "RemeshMesh")["inputs"]
    decimate = only(graph.nodes, "DecimateMesh")["inputs"]
    saved = graph.nodes[graph.mesh_node]["inputs"]
    assert close["mesh"] == [node_id(graph.nodes, "Hi3DRefineMesh"), 0]
    assert close["resolution"] == grid
    assert close["sign_mode"] == "solid"
    assert close["band"] == 1.0
    assert close["smooth_iters"] == 2
    assert decimate["mesh"] == [node_id(graph.nodes, "RemeshMesh"), 0]
    assert decimate["target_face_count"] == REFINED_FACE_CAP
    assert saved["mesh"] == [node_id(graph.nodes, "DecimateMesh"), 0]
    assert saved["filename_prefix"] == "wf_create/run_1/refined"


def test_refine_graph_names_subfolder_models_with_the_engine_separator():
    graph = refine_graph(request(profile=Profile.STRONG), "/")

    names = [
        value
        for node in graph.nodes.values()
        for key, value in node["inputs"].items()
        if key in {"clip_name", "transformer_name", "vae_name"}
    ]
    assert names == [
        "dinov2-large/model.safetensors",
        "clip-vit-large-patch14/model.safetensors",
        "hi3d/model.safetensors",
        "hi3d/transformer_512/model.safetensors",
        "hi3d/transformer_1024/model.safetensors",
    ]
