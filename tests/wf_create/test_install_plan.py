import json

from wf_create.core.install_plan import (
    ENGINE_HEADROOM_BYTES,
    EngineStatus,
    InstallState,
    drop_reused,
    dump_state,
    engine_status,
    finish_step,
    install_steps,
    load_state,
    record_download,
    required_bytes,
    reuse_file,
)
from wf_create.core.manifest import CustomNode, EngineManifest, RemoteFile, Tier
from wf_create.core.profiles import Profile

HASH = "a" * 64


def remote(file_id: str, profiles=frozenset(Profile), size: int = 100_000_000) -> RemoteFile:
    return RemoteFile(
        id=file_id,
        url=f"https://example.org/{file_id}",
        size=size,
        sha256=HASH,
        license="MIT",
        target=f"downloads/{file_id}",
        profiles=profiles,
        tier=Tier.CORE,
    )


MANIFEST = EngineManifest(
    uv={"windows-x86_64": remote("uv-windows-x86_64")},
    python="3.13",
    torch_index="https://example.org/whl/cu130",
    torch_packages=("torch",),
    comfyui=remote("comfyui"),
    nodes=(
        CustomNode("with_requirements", remote("with_requirements"), True),
        CustomNode("plain", remote("plain"), False),
    ),
    models=(
        remote("light_model"),
        remote("strong_model", frozenset({Profile.STRONG})),
    ),
)
PLATFORM = "windows-x86_64"


def ids(profile: Profile, done: frozenset[str] = frozenset()) -> list[str]:
    return [step.id for step in install_steps(MANIFEST, profile, PLATFORM, done)]


def test_install_steps_follow_the_engine_order():
    assert ids(Profile.LIGHT) == [
        "uv",
        "python",
        "venv",
        "torch",
        "comfyui",
        "comfyui-requirements",
        "node:with_requirements",
        "node-requirements:with_requirements",
        "node:plain",
        "model:light_model",
    ]


def test_install_steps_skip_finished_steps():
    done = frozenset({"uv", "python", "venv"})

    remaining = ids(Profile.LIGHT, done)

    assert remaining[0] == "torch"
    assert not done & set(remaining)


def test_install_steps_add_only_missing_models_when_profile_grows():
    finished = frozenset(ids(Profile.LIGHT))

    remaining = ids(Profile.STRONG, finished)

    assert remaining == ["model:strong_model"]


def test_install_steps_have_labels_and_positive_weights():
    steps = install_steps(MANIFEST, Profile.STRONG, PLATFORM, frozenset())

    assert steps
    assert all(step.label and step.weight > 0 for step in steps)


def test_state_round_trips_through_json():
    state = InstallState(
        frozenset({"uv", "model:light_model"}),
        {"light_model": "/data/light.safetensors"},
        {"ComfyUI/models/vae/other.safetensors": "c" * 64},
    )

    text = dump_state(state)

    assert json.loads(text)["version"] == 3
    assert load_state(text) == state


def test_state_remembers_the_profile_it_was_installed_for():
    state = InstallState(frozenset({"uv"}), profile="STRONG")

    assert load_state(dump_state(state)).profile == "STRONG"


def test_load_state_without_a_profile_leaves_it_empty():
    text = json.dumps({"version": 2, "done": ["uv"], "reused": {}, "downloaded": []})

    assert load_state(text) == InstallState(frozenset({"uv"}))


def test_load_state_with_a_profile_that_is_not_text_starts_over():
    text = json.dumps({"version": 2, "done": ["uv"], "reused": {}, "downloaded": [], "profile": 3})

    assert load_state(text) == InstallState()


def test_load_state_of_the_first_version_keeps_its_finished_steps():
    text = json.dumps({"version": 1, "done": ["uv", "python"]})

    assert load_state(text) == InstallState(frozenset({"uv", "python"}))


def test_load_state_of_unknown_version_starts_over():
    text = json.dumps({"version": 99, "done": ["uv"]})

    assert load_state(text) == InstallState()


def test_load_state_of_damaged_text_starts_over():
    assert load_state("{not json") == InstallState()


def test_load_state_with_a_malformed_reused_map_starts_over():
    text = json.dumps({"version": 2, "done": ["uv"], "reused": ["x"], "downloaded": []})

    assert load_state(text) == InstallState()


def test_reuse_file_finishes_the_model_step_and_records_the_path():
    state = reuse_file(InstallState(), "light_model", "/data/light.safetensors")

    assert state.done == {"model:light_model"}
    assert state.reused == {"light_model": "/data/light.safetensors"}
    assert state.downloaded == {}


def test_reused_model_is_not_a_remaining_step():
    state = reuse_file(InstallState(), "light_model", "/data/light.safetensors")

    steps = install_steps(MANIFEST, Profile.LIGHT, PLATFORM, state.done)

    assert "model:light_model" not in [step.id for step in steps]


def test_drop_reused_unfinishes_the_step_and_forgets_the_path():
    state = reuse_file(finish_step(InstallState(), "uv"), "light_model", "/data/a")

    dropped = drop_reused(state, frozenset({"light_model"}))

    assert dropped.done == {"uv"}
    assert dropped.reused == {}


def test_record_download_keeps_one_hash_per_target_and_the_latest_wins():
    state = record_download(InstallState(), "downloads/a", "1" * 64)

    assert record_download(state, "downloads/a", "2" * 64).downloaded == {"downloads/a": "2" * 64}


def test_install_steps_core_tier_skips_extra_models():
    extra = RemoteFile(
        "extra_model",
        "https://example.org/extra",
        100_000_000,
        HASH,
        "MIT",
        "downloads/extra",
        frozenset(Profile),
        Tier.EXTRA,
    )
    manifest = EngineManifest(
        MANIFEST.uv,
        MANIFEST.python,
        MANIFEST.torch_index,
        MANIFEST.torch_packages,
        MANIFEST.comfyui,
        MANIFEST.nodes,
        (*MANIFEST.models, extra),
    )

    everything = install_steps(manifest, Profile.LIGHT, PLATFORM, frozenset())
    core = install_steps(manifest, Profile.LIGHT, PLATFORM, frozenset(), frozenset({Tier.CORE}))

    assert "model:extra_model" in [step.id for step in everything]
    assert "model:extra_model" not in [step.id for step in core]
    assert "model:light_model" in [step.id for step in core]


def test_required_bytes_adds_the_engine_headroom_to_missing_downloads():
    files = [remote("a", size=1000), remote("b", size=500)]

    needed = required_bytes(files, {"downloads/a": 400})

    assert needed == 1100 + ENGINE_HEADROOM_BYTES
    assert ENGINE_HEADROOM_BYTES == 15 * 1024**3


def test_engine_status_is_installed_when_no_core_step_is_left():
    assert engine_status([], frozenset({"uv"})) == EngineStatus.INSTALLED


def test_engine_status_is_partial_when_steps_are_left_after_some_finished():
    steps = install_steps(MANIFEST, Profile.LIGHT, PLATFORM, frozenset({"uv"}))

    assert engine_status(steps, frozenset({"uv"})) == EngineStatus.PARTIAL


def test_engine_status_is_not_installed_when_nothing_finished():
    steps = install_steps(MANIFEST, Profile.LIGHT, PLATFORM, frozenset())

    assert engine_status(steps, frozenset()) == EngineStatus.NOT_INSTALLED
