# Updates: which owned files changed in the manifest, which engine pins moved, who owns what.
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath, PureWindowsPath

from .install_plan import InstallState
from .manifest import EngineManifest, RemoteFile
from .profiles import Profile

# Pins that moved invalidate these steps; "Update Engine" re-runs them, never a hot swap.
_PIN_STEPS = {
    "uv": ("uv",),
    "python": ("python", "venv", "torch", "comfyui-requirements"),
    "torch": ("torch", "comfyui-requirements"),
    "comfyui": ("comfyui", "comfyui-requirements"),
}


@dataclass(frozen=True)
class UpdatePlan:
    download: tuple[RemoteFile, ...] = ()
    delete_after: tuple[str, ...] = ()


def plan_update(
    manifest: EngineManifest,
    profile: Profile,
    downloaded: dict[str, str],
    reused: dict[str, Path],
) -> UpdatePlan:
    wanted = [
        model for model in manifest.models if profile in model.profiles and model.id not in reused
    ]
    known = {model.target for model in manifest.models}
    orphans = sorted(target for target in downloaded if target not in known)
    folders = {PurePosixPath(target).parent for target in orphans}

    download = [
        model
        for model in wanted
        if _changed(model, downloaded) or _replaces_old_name(model, downloaded, folders)
    ]
    planned = {model.target for model in download}
    current = {model.target for model in wanted if downloaded.get(model.target) == model.sha256}
    replaced = {PurePosixPath(target).parent for target in planned | current}
    delete_after = tuple(
        target for target in orphans if PurePosixPath(target).parent in replaced and _safe(target)
    )
    return UpdatePlan(tuple(download), delete_after)


def owned_paths(downloaded: dict[str, str], root: Path) -> list[Path]:
    return [root / target for target in sorted(downloaded) if _safe(target)]


def adopt_manifest_hashes(
    downloaded: dict[str, str], manifest: EngineManifest, sizes: dict[str, int]
) -> dict[str, str]:
    shipped = {model.target: model for model in manifest.models}
    adopted = dict(downloaded)
    for target, digest in downloaded.items():
        model = shipped.get(target)
        if not digest and model is not None and sizes.get(target) == model.size:
            adopted[target] = model.sha256
    return adopted


def engine_pins(manifest: EngineManifest, platform: str) -> dict[str, str]:
    pins = {
        "python": manifest.python,
        "torch": "|".join([manifest.torch_index, *manifest.torch_packages]),
        "comfyui": _fingerprint(manifest.comfyui),
    }
    if platform in manifest.uv:
        pins["uv"] = _fingerprint(manifest.uv[platform])
    for node in manifest.nodes:
        pins[f"node:{node.id}"] = _fingerprint(node.archive)
    return pins


def stale_steps(shipped: dict[str, str], recorded: dict[str, str]) -> frozenset[str]:
    steps: set[str] = set()
    for key, value in shipped.items():
        if key in recorded and recorded[key] != value:
            steps.update(_steps_of(key))
    return frozenset(steps)


def adopt_pins(state: InstallState, shipped: dict[str, str]) -> InstallState:
    # A state written before pins existed adopts the shipped ones for the steps it finished.
    adopted = {key: value for key, value in shipped.items() if key not in state.pins}
    return replace(
        state, pins={**state.pins, **{k: v for k, v in adopted.items() if k in state.done}}
    )


def reconcile_pins(state: InstallState, shipped: dict[str, str]) -> InstallState:
    adopted = adopt_pins(state, shipped)
    return replace(adopted, done=state.done - stale_steps(shipped, state.pins))


def _steps_of(key: str) -> tuple[str, ...]:
    if key.startswith("node:"):
        return key, f"node-requirements:{key.removeprefix('node:')}"
    return _PIN_STEPS[key]


def _fingerprint(file: RemoteFile) -> str:
    return f"{file.url}#{file.sha256}"


def _changed(model: RemoteFile, downloaded: dict[str, str]) -> bool:
    return model.target in downloaded and downloaded[model.target] != model.sha256


def _replaces_old_name(
    model: RemoteFile, downloaded: dict[str, str], orphan_folders: set[PurePosixPath]
) -> bool:
    return model.target not in downloaded and PurePosixPath(model.target).parent in orphan_folders


def _safe(target: str) -> bool:
    posix = PurePosixPath(target)
    windows = PureWindowsPath(target)
    return not (
        posix.is_absolute()
        or windows.is_absolute()
        or windows.drive
        or ".." in posix.parts + windows.parts
    )
