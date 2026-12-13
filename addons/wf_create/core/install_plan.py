# Install plan: ordered engine steps, skipping finished ones, and the install state file.
import json
from dataclasses import dataclass
from enum import StrEnum

from .manifest import EngineManifest, RemoteFile, Tier, bytes_needed
from .profiles import Profile

_STATE_VERSION = 1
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


def load_state(text: str) -> frozenset[str]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return frozenset()
    if not isinstance(data, dict) or data.get("version") != _STATE_VERSION:
        return frozenset()

    done = data.get("done")
    if not isinstance(done, list) or not all(isinstance(item, str) for item in done):
        return frozenset()
    return frozenset(done)


def dump_state(done: frozenset[str]) -> str:
    return json.dumps({"version": _STATE_VERSION, "done": sorted(done)}, indent=2)


def _download_weight(file: RemoteFile) -> float:
    return max(file.size / _UNIT_BYTES, 1.0)
