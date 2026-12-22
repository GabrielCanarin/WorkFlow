from pathlib import Path, PurePosixPath
from urllib.parse import urlparse

import pytest

from wf_create.core.manifest import (
    CORE_TIERS,
    ManifestError,
    RemoteFile,
    Tier,
    bytes_needed,
    files_for,
    load_manifest,
)
from wf_create.core.profiles import Profile

ADDON = Path(__file__).parents[2] / "addons" / "wf_create"
SHIPPED_MANIFEST = ADDON / "engine.toml"
CORE = ADDON / "core"
ALLOWED_HOSTS = {"files.pythonhosted.org", "codeload.github.com", "huggingface.co"}
HASH_A = "a" * 64
HASH_B = "b" * 64
COMMIT = "c" * 40

BASE = f"""
[engine]
python = "3.13"
torch_index = "https://example.org/whl/cu130"
torch_packages = ["torch==2.11.0", "torchvision"]

[uv.windows-x86_64]
url = "https://files.pythonhosted.org/uv-win.whl"
size = 100
sha256 = "{HASH_A}"
license = "MIT"
target = "downloads/uv-win.whl"

[uv.linux-x86_64]
url = "https://files.pythonhosted.org/uv-linux.whl"
size = 200
sha256 = "{HASH_A}"
license = "MIT"
target = "downloads/uv-linux.whl"

[comfyui]
url = "https://codeload.github.com/Comfy-Org/ComfyUI/zip/{COMMIT}"
size = 0
sha256 = ""
license = "GPL-3.0"
target = "downloads/ComfyUI.zip"

[[nodes]]
id = "node-a"
url = "https://codeload.github.com/owner/node-a/zip/{COMMIT}"
size = 0
sha256 = ""
license = "MIT"
target = "downloads/node-a.zip"
requirements = true
"""

MODEL = """
[[models]]
id = "{id}"
url = "{url}"
size = {size}
sha256 = "{sha256}"
license = "MIT"
target = "{target}"
profiles = {profiles}
tier = "{tier}"
"""


def model(**overrides: str | int) -> str:
    fields = {
        "id": "m",
        "url": "https://huggingface.co/x/resolve/rev/m.safetensors",
        "size": 10,
        "sha256": HASH_B,
        "target": "ComfyUI/models/m.safetensors",
        "profiles": '["LIGHT", "STANDARD", "STRONG"]',
        "tier": "CORE",
        **overrides,
    }
    fields["target"] = str(fields["target"]).replace("\\", "\\\\")
    return MODEL.format(**fields)


def _named_in(source: str, model: RemoteFile) -> bool:
    # A generic file name is told apart by the folder the graph asks for.
    path = PurePosixPath(model.target)
    folders = path.parts[path.parts.index("models") + 2 : -1]
    return any(f'"{name}"' in source for name in (path.name, *folders))


def test_load_manifest_reads_every_section():
    text = (
        BASE
        + model(id="core-model")
        + model(
            id="extra-model",
            target="ComfyUI/models/extra.safetensors",
            tier="EXTRA",
            profiles='["STRONG"]',
        )
    )

    manifest = load_manifest(text)

    assert manifest.python == "3.13"
    assert manifest.torch_index == "https://example.org/whl/cu130"
    assert manifest.torch_packages == ("torch==2.11.0", "torchvision")
    assert set(manifest.uv) == {"windows-x86_64", "linux-x86_64"}
    assert manifest.uv["linux-x86_64"].size == 200
    assert manifest.comfyui.target == "downloads/ComfyUI.zip"
    assert [node.id for node in manifest.nodes] == ["node-a"]
    assert manifest.nodes[0].requirements is True
    assert manifest.nodes[0].archive.target == "downloads/node-a.zip"
    assert [item.id for item in manifest.models] == ["core-model", "extra-model"]
    assert manifest.models[1].profiles == frozenset({Profile.STRONG})
    assert manifest.models[1].tier is Tier.EXTRA


def test_load_manifest_accepts_commit_pinned_source_without_hash():
    manifest = load_manifest(BASE)

    assert manifest.comfyui.size == 0
    assert manifest.comfyui.sha256 == ""


@pytest.mark.parametrize(
    "replacement",
    [
        ("zip/" + COMMIT, "zip/main"),
        ("zip/" + COMMIT, "zip/" + "c" * 39),
    ],
)
def test_load_manifest_rejects_missing_hash_outside_commit_pinned_sources(replacement):
    text = BASE.replace(*replacement)

    with pytest.raises(ManifestError, match=r"comfyui|node-a"):
        load_manifest(text)


def test_load_manifest_rejects_model_without_hash_or_size():
    with pytest.raises(ManifestError, match="size must be positive"):
        load_manifest(BASE + model(size=0, sha256=""))

    with pytest.raises(ManifestError, match="sha256"):
        load_manifest(BASE + model(sha256=""))


def test_load_manifest_rejects_http_urls():
    text = BASE + model(url="http://huggingface.co/x/resolve/rev/m.safetensors")

    with pytest.raises(ManifestError, match="https"):
        load_manifest(text)


@pytest.mark.parametrize("sha256", ["abc", "A" * 64, "g" * 64, "a" * 63])
def test_load_manifest_rejects_bad_sha256(sha256):
    with pytest.raises(ManifestError, match="sha256"):
        load_manifest(BASE + model(sha256=sha256))


@pytest.mark.parametrize("target", ["../x", "/x", "ComfyUI/../../x", "C:\\x", "..\\x"])
def test_load_manifest_rejects_target_outside_engine_root(target):
    with pytest.raises(ManifestError, match="target"):
        load_manifest(BASE + model(target=target))


def test_load_manifest_rejects_unknown_profile():
    with pytest.raises(ManifestError, match="profile"):
        load_manifest(BASE + model(profiles='["LIGHT", "HUGE"]'))


def test_load_manifest_rejects_missing_section():
    with pytest.raises(ManifestError, match="comfyui"):
        load_manifest(BASE.split("[comfyui]", maxsplit=1)[0])


def test_files_for_light_skips_standard_only_models():
    text = (
        BASE
        + model(id="everyone")
        + model(
            id="standard-only", profiles='["STANDARD", "STRONG"]', target="ComfyUI/models/s.bin"
        )
    )
    manifest = load_manifest(text)

    light = [file.id for file in files_for(manifest, Profile.LIGHT, "windows-x86_64")]
    standard = [file.id for file in files_for(manifest, Profile.STANDARD, "windows-x86_64")]

    assert light == ["uv-windows-x86_64", "comfyui", "node-a", "everyone"]
    assert standard == [*light, "standard-only"]


def test_files_for_lists_core_tier_before_extra_tier():
    text = (
        BASE
        + model(id="extra", tier="EXTRA", target="ComfyUI/models/e.bin")
        + model(id="core", tier="CORE", target="ComfyUI/models/c.bin")
    )
    manifest = load_manifest(text)

    ids = [file.id for file in files_for(manifest, Profile.STRONG, "linux-x86_64")]

    assert ids == ["uv-linux-x86_64", "comfyui", "node-a", "core", "extra"]


def test_files_for_unknown_platform_raises():
    manifest = load_manifest(BASE)

    with pytest.raises(ManifestError, match="darwin"):
        files_for(manifest, Profile.LIGHT, "darwin-arm64")


def remote(id: str, size: int, target: str) -> RemoteFile:
    return RemoteFile(id, "https://x/y", size, HASH_A, "MIT", target, frozenset(Profile), Tier.CORE)


def test_bytes_needed_subtracts_partial_downloads():
    files = [remote("a", 100, "a.bin"), remote("b", 50, "b.bin"), remote("c", 0, "c.zip")]

    needed = bytes_needed(files, {"a.bin": 40, "b.bin": 80, "other": 5})

    assert needed == 60


def test_shipped_engine_manifest_is_valid_and_has_standard_models():
    manifest = load_manifest(SHIPPED_MANIFEST.read_text(encoding="utf-8"))

    files = files_for(manifest, Profile.STANDARD, "windows-x86_64")

    hosts = {urlparse(file.url).hostname for file in files}
    assert hosts <= ALLOWED_HOSTS
    assert {"birefnet", "pixal3d"} <= {
        file.id for file in manifest.models if Profile.STANDARD in file.profiles
    }
    assert {file.id for file in files} >= {"uv-windows-x86_64", "comfyui", "birefnet", "pixal3d"}
    assert all(file.license for file in files)
    assert [node.id for node in manifest.nodes] == ["ComfyUI-Hi3D"]
    assert all(model.tier is Tier.CORE for model in manifest.models)
    assert {urlparse(f.url).hostname for f in manifest.uv.values()} == {"files.pythonhosted.org"}


def test_shipped_engine_manifest_downloads_only_models_a_graph_loads():
    manifest = load_manifest(SHIPPED_MANIFEST.read_text(encoding="utf-8"))
    graphs = "".join(path.read_text(encoding="utf-8") for path in CORE.glob("*.py"))

    unused = [model.id for model in manifest.models if not _named_in(graphs, model)]

    assert unused == []


def test_load_manifest_rejects_torch_packages_that_are_not_a_list():
    text = BASE.replace(
        'torch_packages = ["torch==2.11.0", "torchvision"]', 'torch_packages = "torch"'
    )

    with pytest.raises(ManifestError, match="torch_packages"):
        load_manifest(text)


def test_load_manifest_rejects_duplicate_targets():
    text = BASE + model() + model(id="m2")

    with pytest.raises(ManifestError, match="target"):
        load_manifest(text)


def test_files_for_core_tiers_only_skips_extra_models():
    text = (
        BASE
        + model(id="extra", tier="EXTRA", target="ComfyUI/models/e.bin")
        + model(id="core", tier="CORE", target="ComfyUI/models/c.bin")
    )
    manifest = load_manifest(text)

    files = files_for(manifest, Profile.STRONG, "linux-x86_64", CORE_TIERS)

    assert [file.id for file in files] == ["uv-linux-x86_64", "comfyui", "node-a", "core"]


def test_shipped_engine_manifest_pins_the_ultratex_models():
    manifest = load_manifest(SHIPPED_MANIFEST.read_text(encoding="utf-8"))
    pinned = "https://huggingface.co/Comfy-Org/UltraTex/resolve/42368baa82740df7888146a94989eb9f566651bd/"

    ultratex = {model.id: model for model in manifest.models if model.url.startswith(pinned)}

    assert set(ultratex) == {
        "klein9b_int8",
        "klein9b_distill_lora",
        "ultratex_albedo_lora",
        "ultratex_mr_lora",
        "ultratex_vae",
        "klein9b_empty_prompt",
    }
    assert all(model.tier is Tier.CORE for model in ultratex.values())
    assert all(model.profiles == frozenset(Profile) for model in ultratex.values())
    assert all(model.license == "FLUX Non-Commercial" for model in ultratex.values())


REFINE_PROFILES = {
    "hi3d_transformer_512": frozenset(Profile),
    "hi3d_transformer_512_config": frozenset(Profile),
    "hi3d_vae": frozenset(Profile),
    "hi3d_vae_config": frozenset(Profile),
    "dinov2_large": frozenset(Profile),
    "clip_vit_large": frozenset(Profile),
    "hi3d_transformer_1024": frozenset({Profile.STANDARD, Profile.STRONG}),
    "hi3d_transformer_1024_config": frozenset({Profile.STANDARD, Profile.STRONG}),
    "judge_qwen3vl_4b": frozenset(Profile),
}


def test_shipped_engine_manifest_pins_the_refinement_models_per_profile():
    manifest = load_manifest(SHIPPED_MANIFEST.read_text(encoding="utf-8"))

    refine = {model.id: model for model in manifest.models if model.id in REFINE_PROFILES}

    assert {model_id: model.profiles for model_id, model in refine.items()} == REFINE_PROFILES
    revisions = [model.url.split("/")[6] for model in refine.values()]
    assert all("/resolve/" in model.url for model in refine.values())
    assert all(len(revision) == 40 for revision in revisions)
    assert all(model.tier is Tier.CORE for model in refine.values())


PARTS_MODELS = {
    "qwen_edit_2511_int8": (
        "ComfyUI/models/diffusion_models/qwen_image_edit_2511_int8_convrot.safetensors"
    ),
    "qwen_edit_2511_lightning": (
        "ComfyUI/models/loras/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"
    ),
    "qwen_image_text_encoder": (
        "ComfyUI/models/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors"
    ),
    "qwen_image_vae": "ComfyUI/models/vae/qwen_image_vae.safetensors",
}


def test_shipped_engine_manifest_pins_the_parts_models_on_every_profile():
    manifest = load_manifest(SHIPPED_MANIFEST.read_text(encoding="utf-8"))

    parts = {model.id: model for model in manifest.models if model.id in PARTS_MODELS}

    assert {model_id: model.target for model_id, model in parts.items()} == PARTS_MODELS
    assert all(model.profiles == frozenset(Profile) for model in parts.values())
    assert all(model.tier is Tier.CORE for model in parts.values())
    assert all(len(model.url.split("/")[6]) == 40 for model in parts.values())
    assert all(model.license == "Apache-2.0" for model in parts.values())


def test_shipped_engine_manifest_pins_the_model_that_finds_the_parts():
    manifest = load_manifest(SHIPPED_MANIFEST.read_text(encoding="utf-8"))

    (sam,) = [model for model in manifest.models if model.id == "sam3"]

    assert sam.target == "ComfyUI/models/checkpoints/sam3.1_multiplex_fp16.safetensors"
    assert sam.profiles == frozenset(Profile)
    assert sam.tier is Tier.CORE
    assert len(sam.url.split("/")[6]) == 40


def test_shipped_engine_manifest_installs_hi3d_with_its_requirements():
    manifest = load_manifest(SHIPPED_MANIFEST.read_text(encoding="utf-8"))

    [node] = manifest.nodes

    assert node.requirements
    assert node.archive.url.endswith("/zip/dc7addcca2c15f7a792a5b4073d48176a558810d")
