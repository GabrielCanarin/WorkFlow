# Engine installer: runs the install plan step by step and records every finished step.
import os
import subprocess
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..core.engine_cli import EnginePaths, node_requirements_command, uv_commands, uv_environment
from ..core.install_plan import Step, dump_state, install_steps, load_state
from ..core.manifest import EngineManifest, RemoteFile, Tier
from ..core.profiles import Profile
from .fetch import (
    Cancelled,
    DamagedArchiveError,
    DownloadCancelled,
    DownloadError,
    download,
    extract,
    extract_file,
)

Runner = Callable[[list[str], Path, dict[str, str]], None]
Report = Callable[[float, str], None]

_COMMAND_INDEX = {"python": 0, "venv": 1, "torch": 2, "comfyui-requirements": 3}


@dataclass(frozen=True)
class _Context:
    manifest: EngineManifest
    paths: EnginePaths
    platform: str
    commands: list[list[str]]
    run: Runner
    cancelled: Cancelled


def subprocess_runner(log: Path) -> Runner:
    def run(command: list[str], cwd: Path, env: dict[str, str]) -> None:
        log.parent.mkdir(parents=True, exist_ok=True)
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        with log.open("ab") as output:
            subprocess.run(
                command,
                cwd=cwd,
                env={**os.environ, **env},
                stdout=output,
                stderr=subprocess.STDOUT,
                creationflags=flags,
                check=True,
            )

    return run


def install(  # noqa: PLR0913, PLR0917 - signature fixed by the install contract
    manifest: EngineManifest,
    profile: Profile,
    paths: EnginePaths,
    platform: str,
    run: Runner,
    report: Report,
    cancelled: Cancelled,
    tiers: frozenset[Tier] = frozenset(Tier),
) -> None:
    paths.root.mkdir(parents=True, exist_ok=True)
    paths.log.parent.mkdir(parents=True, exist_ok=True)
    done = _read_state(paths)
    steps = install_steps(manifest, profile, platform, done, tiers)
    total = sum(step.weight for step in steps)
    context = _Context(manifest, paths, platform, uv_commands(paths, manifest), run, cancelled)
    finished = 0.0

    for step in steps:
        if cancelled():
            raise DownloadCancelled(f"Install cancelled before {step.label.lower()}.")

        def step_progress(part: float, step: Step = step, base: float = finished) -> None:
            report((base + step.weight * min(max(part, 0.0), 1.0)) / total, step.label)

        step_progress(0.0)
        _run_step(step, context, step_progress)
        finished += step.weight
        done = done | {step.id}
        _write_state(paths, done)
        step_progress(1.0)

    if not steps:
        report(1.0, "Engine already installed")


def _run_step(step: Step, context: _Context, progress: Callable[[float], None]) -> None:
    manifest, paths, run = context.manifest, context.paths, context.run
    cancelled = context.cancelled
    kind, _, name = step.id.partition(":")
    if step.id in _COMMAND_INDEX:
        _run_uv(context.commands[_COMMAND_INDEX[step.id]], paths, run)
    elif step.id == "uv":
        wheel = _fetch(manifest.uv[context.platform], paths, progress, cancelled)
        extract_file(wheel, _uv_member(wheel, paths.uv.name), paths.uv)
    elif step.id == "comfyui":
        _extract_download(_fetch(manifest.comfyui, paths, progress, cancelled), paths.comfyui)
    elif kind == "node":
        node = next(node for node in manifest.nodes if node.id == name)
        archive = _fetch(node.archive, paths, progress, cancelled)
        _extract_download(archive, _node_dir(paths, name))
    elif kind == "node-requirements":
        _run_uv(node_requirements_command(paths, _node_dir(paths, name)), paths, run)
    else:
        model = next(model for model in manifest.models if model.id == name)
        _fetch(model, paths, progress, cancelled)


def _extract_download(archive: Path, destination: Path) -> None:
    try:
        extract(archive, destination)
    except DamagedArchiveError:
        # Commit-pinned archives have no checksum, so a kept damaged copy would be reused forever.
        archive.unlink(missing_ok=True)
        raise


def _run_uv(command: list[str], paths: EnginePaths, run: Runner) -> None:
    run(command, paths.root, uv_environment(paths))


def _fetch(
    file: RemoteFile, paths: EnginePaths, progress: Callable[[float], None], cancelled: Cancelled
) -> Path:
    def on_bytes(done: int, total: int) -> None:
        progress(done / total if total else 0.0)

    return download(file, paths.root, on_bytes, cancelled)


def _node_dir(paths: EnginePaths, node_id: str) -> Path:
    return paths.comfyui / "custom_nodes" / node_id


def _uv_member(wheel: Path, executable: str) -> str:
    try:
        with zipfile.ZipFile(wheel) as opened:
            names = opened.namelist()
    except zipfile.BadZipFile as error:
        raise DownloadError(f"{wheel.name} is not a valid zip file: {error}") from error

    matches = [
        name
        for name in names
        if name.endswith(f".data/scripts/{executable}") and name.count("/") == 2
    ]
    if len(matches) != 1:
        raise DownloadError(f"Expected one {executable} in {wheel.name}, found {matches}.")
    return matches[0]


def _read_state(paths: EnginePaths) -> frozenset[str]:
    if not paths.state_file.is_file():
        return frozenset()
    return load_state(paths.state_file.read_text(encoding="utf-8"))


def _write_state(paths: EnginePaths, done: frozenset[str]) -> None:
    temporary = paths.state_file.with_name(paths.state_file.name + ".tmp")
    temporary.write_text(dump_state(done), encoding="utf-8")
    temporary.replace(paths.state_file)
