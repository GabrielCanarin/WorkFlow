# Install plan: ordered engine steps, skipping finished ones, and the install state file.
import json
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path

from .manifest import EngineManifest, RemoteFile, Tier, bytes_needed
from .profiles import Profile

BYTES_PER_GB = 1024**3
_STATE_VERSION = 3
_UNIT_BYTES = 100_000_000
_COMMAND_WEIGHTS = {"python": 5.0, "venv": 1.0, "torch": 30.0, "comfyui-requirements": 10.0}
_NODE_REQUIREMENTS_WEIGHT = 2.0
# Python, PyTorch and the commit-pinned ComfyUI zip have no size in the manifest.
ENGINE_HEADROOM_BYTES = 15 * BYTES_PER_GB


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
                Step(model_step(model.id), f"Downloading {model.id}", _download_weight(model))
            )
    return [step for step in steps if step.id not in done]


def model_step(file_id: str) -> str:
    return f"model:{file_id}"


def required_bytes(files: list[RemoteFile], present: dict[str, int]) -> int:
    return bytes_needed(files, present) + ENGINE_HEADROOM_BYTES


@dataclass(frozen=True)
class InstallState:
    done: frozenset[str] = frozenset()
    reused: dict[str, str] = field(default_factory=dict)
    downloaded: dict[str, str] = field(default_factory=dict)
    profile: str = ""
    pins: dict[str, str] = field(default_factory=dict)


def reused_paths(state: InstallState) -> dict[str, Path]:
    return {file_id: Path(path) for file_id, path in state.reused.items()}


def finish_step(state: InstallState, step_id: str) -> InstallState:
    return replace(state, done=state.done | {step_id})


def reuse_file(state: InstallState, file_id: str, path: str) -> InstallState:
    reused = {**state.reused, file_id: path}
    return replace(state, done=state.done | {model_step(file_id)}, reused=reused)


def drop_reused(state: InstallState, file_ids: frozenset[str]) -> InstallState:
    reused = {key: value for key, value in state.reused.items() if key not in file_ids}
    done = state.done - {model_step(file_id) for file_id in file_ids}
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
    done, reused = data.get("done"), data.get("reused")
    downloaded, pins = data.get("downloaded"), data.get("pins", {})
    profile = data.get("profile", "")
    if data.get("version") != _STATE_VERSION or not _texts(done) or not isinstance(profile, str):
        return None
    if not (_text_map(reused) and _text_map(downloaded) and _text_map(pins)):
        return None
    return InstallState(frozenset(done), dict(reused), dict(downloaded), profile, dict(pins))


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
