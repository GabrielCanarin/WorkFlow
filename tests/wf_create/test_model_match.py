from pathlib import Path, PureWindowsPath

from builders import remote_file

from wf_create.core.manifest import RemoteFile
from wf_create.core.model_match import Found, candidates, extra_model_paths_yaml, model_kind


def wanted(file_id: str, target: str, size: int) -> RemoteFile:
    return remote_file(file_id, target=target, size=size, sha256="0" * 64)


def found(path: str, size: int) -> Found:
    return Found(Path(path), size, 1)


def test_candidates_match_name_and_size_only():
    files = [wanted("vae", "ComfyUI/models/vae/trellis.safetensors", 100)]
    same = found("/a/vae/trellis.safetensors", 100)
    other_size = found("/b/vae/trellis.safetensors", 99)
    other_name = found("/c/vae/other.safetensors", 100)

    result = candidates(files, [same, other_size, other_name])

    assert result == {"vae": [same]}


def test_candidates_leave_out_files_without_a_match():
    files = [wanted("vae", "ComfyUI/models/vae/trellis.safetensors", 100)]

    assert candidates(files, [found("/a/nothing.bin", 100)]) == {}


def test_model_kind_reads_the_models_subfolder():
    assert model_kind("ComfyUI/models/diffusion_models/pixal3d.safetensors") == "diffusion_models"
    assert model_kind("ComfyUI/models/vae/x/y.safetensors") == "vae"


def test_extra_model_paths_yaml_lists_parent_folders_per_kind():
    targets = {
        "a": "ComfyUI/models/vae/a.safetensors",
        "b": "ComfyUI/models/vae/b.safetensors",
        "c": "ComfyUI/models/diffusion_models/c.safetensors",
    }
    reused = {
        "a": Path("/data/one/a.safetensors"),
        "b": Path("/data/two/b.safetensors"),
        "c": Path("/data/one/c.safetensors"),
    }

    text = extra_model_paths_yaml(reused, targets)

    assert text.startswith("wf_create_reuse:\n")
    assert "    vae: |\n        /data/one\n        /data/two\n" in text
    assert "    diffusion_models: |\n        /data/one\n" in text
    assert text.count("/data/one") == 2


def test_extra_model_paths_yaml_shares_a_folder_between_files_once():
    targets = {"a": "ComfyUI/models/vae/a.safetensors", "b": "ComfyUI/models/vae/b.safetensors"}
    reused = {"a": Path("/data/a.safetensors"), "b": Path("/data/b.safetensors")}

    text = extra_model_paths_yaml(reused, targets)

    assert text.count("/data") == 1


def test_extra_model_paths_yaml_uses_forward_slashes_for_windows_paths():
    targets = {"a": "ComfyUI/models/vae/a.safetensors"}
    reused = {"a": PureWindowsPath("D:\\My Models\\vae\\a.safetensors")}

    text = extra_model_paths_yaml(reused, targets)

    assert "        D:/My Models/vae\n" in text
    assert "\\" not in text


def test_extra_model_paths_yaml_is_empty_without_reused_files():
    assert extra_model_paths_yaml({}, {"a": "ComfyUI/models/vae/a.safetensors"}) == ""


def test_extra_model_paths_yaml_ignores_files_the_manifest_no_longer_lists():
    targets = {"a": "ComfyUI/models/vae/a.safetensors", "odd": "ComfyUI/other/odd.bin"}
    reused = {
        "a": Path("/data/a.safetensors"),
        "gone": Path("/data/gone.safetensors"),
        "odd": Path("/data/odd.bin"),
    }

    text = extra_model_paths_yaml(reused, targets)

    assert "/data" in text
    assert "gone" not in text
    assert "odd" not in text


def test_candidates_match_a_nested_target_by_its_folder_too():
    files = [wanted("dino", "ComfyUI/models/clip_vision/dinov2-large/model.safetensors", 100)]
    nested = found("/a/clip_vision/dinov2-large/model.safetensors", 100)
    elsewhere = found("/b/clip_vision/clip-vit-large-patch14/model.safetensors", 100)

    assert candidates(files, [nested, elsewhere]) == {"dino": [nested]}


def test_extra_model_paths_yaml_lists_the_kind_folder_of_a_nested_target():
    # ComfyUI names a file by its path below the listed folder, so the graph's "dinov2-large/..."
    # only resolves when the folder above the nested subfolder is listed.
    targets = {"dino": "ComfyUI/models/clip_vision/dinov2-large/model.safetensors"}
    reused = {"dino": PureWindowsPath("D:\\Comfy\\clip_vision\\dinov2-large\\model.safetensors")}

    text = extra_model_paths_yaml(reused, targets)

    assert "    clip_vision: |\n        D:/Comfy/clip_vision\n" in text
