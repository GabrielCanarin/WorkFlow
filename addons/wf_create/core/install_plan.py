# Install plan: ordered engine steps, skipping finished ones, and the install state file.
import json
from dataclasses import dataclass, field, replace
from enum import StrEnum

from .manifest import EngineManifest, RemoteFile, Tier, bytes_needed
from .profiles import Profile

_STATE_VERSION = 3
_SECOND_STATE_VERSION = 2
_FIRST_STATE_VERSION = 1
_UNIT_BYTES = 100_000_000
_COMMAND_WEIGHTS = {"python": 5.0, "venv": 1.0, "torch": 30.0, "comfyui-requirements": 10.0}
_NODE_REQUIREMENTS_WEIGHT = 2.0
# Python, PyTorch and the commit-pinned ComfyUI zip have no size in the manifest.
ENGINE_HEADROOM_BYTES = 15 * 1024**3


@dataclass(frozen=True)
class Step:
    id: str
    label: str
    weight: float


class EngineStatus(StrEnum):
    NOT_INSTALLED = "not installed"
    PARTIAL = "partially installed"
    INSTALLED = "installed"


def engine_status(remaining: list[Step], done: frozenset[str]) -> EngineStatus:
    if not remaining:
        return EngineStatus.INSTALLED
    return EngineStatus.PARTIAL if done else EngineStatus.NOT_INSTALLED


def install_steps(
    manifest: EngineManifest,
    profile: Profile,
    platform: str,
    done: frozenset[str],
    tiers: frozenset[Tier] = frozenset(Tier),
) -> list[Step]:
    steps = [
        Step("uv", "Downloading uv", _download_weight(manifest.uv[platform])),
        Step("python", "Installing Python", _COMMAND_WEIGHTS["python"]),
        Step("venv", "Creating the environment", _COMMAND_WEIGHTS["venv"]),
        Step("torch", "Installing PyTorch", _COMMAND_WEIGHTS["torch"]),
        Step("comfyui", "Downloading ComfyUI", _download_weight(manifest.comfyui)),
        Step(
            "comfyui-requirements",
            "Installing ComfyUI requirements",
            _COMMAND_WEIGHTS["comfyui-requirements"],
        ),
    ]
    for node in manifest.nodes:
        steps.append(
            Step(f"node:{node.id}", f"Downloading {node.id}", _download_weight(node.archive))
        )
        if node.requirements:
            steps.append(
                Step(
                    f"node-requirements:{node.id}",
                    f"Installing {node.id} requirements",
                    _NODE_REQUIREMENTS_WEIGHT,
                )
            )
    for model in manifest.models:
        if profile in model.profiles and model.tier in tiers:
            steps.append(
                Step(f"model:{model.id}", f"Downloading {model.id}", _download_weight(model))
            )
    return [step for step in steps if step.id not in done]


def required_bytes(files: list[RemoteFile], present: dict[str, int]) -> int:
    return bytes_needed(files, present) + ENGINE_HEADROOM_BYTES


@dataclass(frozen=True)
class InstallState:
    done: frozenset[str] = frozenset()
    reused: dict[str, str] = field(default_factory=dict)
    downloaded: dict[str, str] = field(default_factory=dict)
    profile: str = ""
    pins: dict[str, str] = field(default_factory=dict)


def finish_step(state: InstallState, step_id: str) -> InstallState:
    return replace(state, done=state.done | {step_id})


def reuse_file(state: InstallState, file_id: str, path: str) -> InstallState:
    reused = {**state.reused, file_id: path}
    return replace(state, done=state.done | {f"model:{file_id}"}, reused=reused)


def drop_reused(state: InstallState, file_ids: frozenset[str]) -> InstallState:
    reused = {key: value for key, value in state.reused.items() if key not in file_ids}
    done = state.done - {f"model:{file_id}" for file_id in file_ids}
    return replace(state, done=done, reused=reused)


def record_download(state: InstallState, target: str, sha256: str) -> InstallState:
    return replace(state, downloaded={**state.downloaded, target: sha256})


def forget_download(state: InstallState, target: str) -> InstallState:
    downloaded = {key: value for key, value in state.downloaded.items() if key != target}
    return replace(state, downloaded=downloaded)


def record_pins(state: InstallState, pins: dict[str, str]) -> InstallState:
    return replace(state, pins={**state.pins, **pins})


def load_state(text: str) -> InstallState:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return InstallState()
    if not isinstance(data, dict):
        return InstallState()
    return _from_json(data) or InstallState()


def _from_json(data: dict) -> InstallState | None:
    done = data.get("done")
    if not _texts(done):
        return None
    version = data.get("version")
    if version == _FIRST_STATE_VERSION:
        return InstallState(frozenset(done))
    if version not in (_SECOND_STATE_VERSION, _STATE_VERSION):
        return None

    reused, profile = data.get("reused"), data.get("profile", "")
    if not _text_map(reused) or not isinstance(profile, str):
        return None
    downloaded, pins = _downloads_and_pins(data, version)
    if downloaded is None or pins is None:
        return None
    return InstallState(frozenset(done), dict(reused), downloaded, profile, pins)


def _downloads_and_pins(
    data: dict, version: int
) -> tuple[dict[str, str] | None, dict[str, str] | None]:
    downloaded, pins = data.get("downloaded"), data.get("pins", {})
    if version == _SECOND_STATE_VERSION:
        # The list form recorded targets only; an empty hash means "unknown, treat as changed".
        return (dict.fromkeys(downloaded, "") if _texts(downloaded) else None), {}
    if not _text_map(downloaded) or not _text_map(pins):
        return None, None
    return dict(downloaded), dict(pins)


def dump_state(state: InstallState) -> str:
    return json.dumps(
        {
            "version": _STATE_VERSION,
            "done": sorted(state.done),
            "reused": dict(sorted(state.reused.items())),
            "downloaded": dict(sorted(state.downloaded.items())),
            "profile": state.profile,
            "pins": dict(sorted(state.pins.items())),
        },
        indent=2,
    )


def _text_map(value: object) -> bool:
    return isinstance(value, dict) and all(
        isinstance(key, str) and isinstance(item, str) for key, item in value.items()
    )


def _texts(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _download_weight(file: RemoteFile) -> float:
    return max(file.size / _UNIT_BYTES, 1.0)
