# Engine installer: runs the install plan step by step and records every finished step.
import subprocess
import threading
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from ..core.engine_cli import EnginePaths, node_requirements_command, uv_commands, uv_environment
from ..core.install_plan import (
    InstallState,
    Step,
    drop_reused,
    dump_state,
    finish_step,
    install_steps,
    load_state,
    record_download,
    reuse_file,
)
from ..core.manifest import EngineManifest, RemoteFile, Tier
from ..core.profiles import Profile
from . import discover
from .fetch import (
    Cancelled,
    DamagedArchiveError,
    DownloadCancelled,
    DownloadError,
    download,
    extract,
    extract_file,
)
from .processes import clean_environment, kill_tree, process_options

Runner = Callable[[list[str], Path, dict[str, str], Cancelled], None]
Report = Callable[[float, str], None]

_POLL_SECONDS = 0.25
_COMMAND_INDEX = {"python": 0, "venv": 1, "torch": 2, "comfyui-requirements": 3}


@dataclass(frozen=True)
class _Context:
    manifest: EngineManifest
    paths: EnginePaths
    platform: str
    commands: list[list[str]]
    run: Runner
    cancelled: Cancelled


class CommandError(RuntimeError):
    pass


class SubprocessRunner:
    def __init__(self, log: Path) -> None:
        self._log = log
        self._lock = threading.Lock()
        self._process: subprocess.Popen[bytes] | None = None
        self._stopped = False

    def __call__(
        self, command: list[str], cwd: Path, env: dict[str, str], cancelled: Cancelled
    ) -> None:
        self._log.parent.mkdir(parents=True, exist_ok=True)
        with self._log.open("ab") as output:
            process = self._spawn(command, cwd, env, output)
            try:
                code = self._wait(process, cancelled)
            finally:
                kill_tree(process)
                with self._lock:
                    self._process = None
        if code != 0:
            raise CommandError(
                f"{_describe(command)} failed with exit code {code}. See the log at {self._log}."
            )

    def stop(self) -> None:
        with self._lock:
            self._stopped = True
            process = self._process
        if process is not None:
            kill_tree(process)

    def _spawn(
        self, command: list[str], cwd: Path, env: dict[str, str], output: IO[bytes]
    ) -> subprocess.Popen[bytes]:
        with self._lock:
            if self._stopped:
                raise DownloadCancelled("Install cancelled.")
            try:
                process = subprocess.Popen(
                    command,
                    cwd=cwd,
                    env=clean_environment(env),
                    stdin=subprocess.DEVNULL,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    **process_options(),
                )
            except OSError as error:
                raise CommandError(
                    f"{_describe(command)} could not start: {error}. See the log at {self._log}."
                ) from error
            self._process = process
            return process

    def _wait(self, process: subprocess.Popen[bytes], cancelled: Cancelled) -> int:
        while True:
            try:
                code = process.wait(_POLL_SECONDS)
            except subprocess.TimeoutExpired:
                if cancelled() or self._stopped:
                    raise DownloadCancelled("Install cancelled.") from None
                continue
            if code != 0 and (cancelled() or self._stopped):
                raise DownloadCancelled("Install cancelled.")
            return code


def subprocess_runner(log: Path) -> SubprocessRunner:
    return SubprocessRunner(log)


def _describe(command: list[str]) -> str:
    words = [word for word in command[1:] if word.isalpha()][:2]
    return " ".join(["uv", *words])


def install(  # noqa: PLR0913, PLR0917 - signature fixed by the install contract
    manifest: EngineManifest,
    profile: Profile,
    paths: EnginePaths,
    platform: str,
    run: Runner,
    report: Report,
    cancelled: Cancelled,
    tiers: frozenset[Tier] = frozenset(Tier),
    roots: list[Path] | None = None,
) -> None:
    paths.root.mkdir(parents=True, exist_ok=True)
    paths.log.parent.mkdir(parents=True, exist_ok=True)
    validate_reused(paths)
    current = _reuse_models(manifest, profile, paths, tiers, roots or [], report, cancelled)
    steps = install_steps(manifest, profile, platform, current.done, tiers)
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
        current = _finished(read_state(paths), step, manifest)
        _write_state(paths, current)
        step_progress(1.0)

    if not steps:
        report(1.0, "Engine already installed")


def _run_step(step: Step, context: _Context, progress: Callable[[float], None]) -> None:
    manifest, paths = context.manifest, context.paths
    cancelled = context.cancelled
    kind, _, name = step.id.partition(":")
    if step.id in _COMMAND_INDEX:
        _run_uv(context.commands[_COMMAND_INDEX[step.id]], context)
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
        _run_uv(node_requirements_command(paths, _node_dir(paths, name)), context)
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


def _run_uv(command: list[str], context: _Context) -> None:
    paths = context.paths
    context.run(command, paths.root, uv_environment(paths), context.cancelled)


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


def read_state(paths: EnginePaths) -> InstallState:
    if not paths.state_file.is_file():
        return InstallState()
    return load_state(paths.state_file.read_text(encoding="utf-8"))


def validate_reused(paths: EnginePaths) -> list[str]:
    current = read_state(paths)
    valid = discover.still_valid(
        {key: Path(value) for key, value in current.reused.items()}, paths.hash_cache
    )
    gone = frozenset(current.reused) - frozenset(valid)
    if gone:
        _write_state(paths, drop_reused(current, gone))
    return sorted(gone)


def _reuse_models(  # noqa: PLR0913, PLR0917 - everything the scan needs from install()
    manifest: EngineManifest,
    profile: Profile,
    paths: EnginePaths,
    tiers: frozenset[Tier],
    roots: list[Path],
    report: Report,
    cancelled: Cancelled,
) -> InstallState:
    current = read_state(paths)
    wanted = [
        model
        for model in manifest.models
        if profile in model.profiles
        and model.tier in tiers
        and f"model:{model.id}" not in current.done
    ]
    if not wanted or not roots:
        return current

    label = "Looking for models you already have"
    report(0.0, label)

    def on_progress(part: float) -> None:
        report(0.0, f"{label} ({part:.0%})")

    found = discover.scan(roots, wanted, paths.hash_cache, cancelled, on_progress, paths.root)
    for file_id, path in found.items():
        current = reuse_file(current, file_id, str(path))
    if found:
        _write_state(paths, current)
    return current


def _finished(state: InstallState, step: Step, manifest: EngineManifest) -> InstallState:
    state = finish_step(state, step.id)
    kind, _, name = step.id.partition(":")
    if kind == "model":
        model = next(model for model in manifest.models if model.id == name)
        state = record_download(state, model.target)
    return state


def _write_state(paths: EnginePaths, state: InstallState) -> None:
    temporary = paths.state_file.with_name(paths.state_file.name + ".tmp")
    temporary.write_text(dump_state(state), encoding="utf-8")
    temporary.replace(paths.state_file)
