# The two live objects of the stage: the engine process and the single background job (ADR 0007).
import atexit
import contextlib
import functools
import os
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import bpy

from . import preferences
from .core.download_queue import core_ready, queued_files
from .core.engine_cli import EnginePaths, comfy_arguments
from .core.install_plan import EngineStatus, InstallState, engine_status, install_steps
from .core.manifest import EngineManifest, ManifestError, Tier, load_manifest
from .core.profiles import Profile
from .core.updates import (
    adopt_manifest_hashes,
    adopt_pins,
    engine_pins,
    plan_update,
    stale_steps,
)
from .runtime.background import BackgroundDownloads
from .runtime.engine import EngineError, EngineSession
from .runtime.install_state import read_state, update_state
from .runtime.jobs import Job

session: EngineSession | None = None
job: Job | None = None
background: BackgroundDownloads | None = None

CORE_TIERS = frozenset({Tier.CORE})


def platform_name() -> str:
    machine = "x86_64"
    if sys.platform == "win32":
        return f"windows-{machine}"
    if sys.platform.startswith("linux"):
        return f"linux-{machine}"
    return ""


@functools.cache
def _shipped_manifest() -> EngineManifest:
    return load_manifest((Path(__file__).parent / "engine.toml").read_text(encoding="utf-8"))


def load_engine_manifest() -> EngineManifest:
    # The panel asks on every redraw; the file shipped with the extension never changes.
    return _shipped_manifest()


ENGINE_SUBFOLDER = "WorkFlowEngine"


def default_engine_root() -> Path:
    try:
        return Path(bpy.utils.extension_path_user(__package__, path="engine", create=False))
    except ValueError:
        # Loaded as a plain add-on (development, headless tests): there is no extension folder.
        return Path(bpy.utils.user_resource("CONFIG")) / "wf_create" / "engine"


def engine_root() -> Path:
    chosen = preferences.engine_folder(bpy.context)
    if chosen is None or not chosen.is_absolute():
        return default_engine_root()
    return chosen / ENGINE_SUBFOLDER


def engine_paths() -> EnginePaths:
    return EnginePaths(engine_root(), windows=os.name == "nt")


def engine_status_for(profile: Profile) -> EngineStatus:
    platform = platform_name()
    if not platform:
        return EngineStatus.NOT_INSTALLED
    paths = engine_paths()
    manifest = load_engine_manifest()
    done = read_state(paths).done
    remaining = install_steps(manifest, profile, platform, done, CORE_TIERS)
    return engine_status(remaining, done)


def engine_update_available() -> bool:
    try:
        manifest = load_engine_manifest()
        recorded = read_state(engine_paths()).pins
    except (ManifestError, OSError, ValueError):
        return False
    return bool(stale_steps(engine_pins(manifest, platform_name()), recorded))


def engine_idle() -> bool:
    return session is None or session.idle()


def free_engine_memory() -> None:
    if session is not None and session.running():
        with contextlib.suppress(EngineError):
            session.free_memory()


def online() -> bool:
    return bpy.app.online_access


def background_running() -> bool:
    return background is not None and background.snapshot().running


def background_alive() -> bool:
    return background is not None and background.alive()


def stop_background() -> None:
    if background is not None:
        background.stop()


def _stored_profile(stored: InstallState) -> Profile | None:
    try:
        return Profile(stored.profile)
    except ValueError:
        return None


def prepare_background(paths: EnginePaths) -> bool:
    # Main thread only: it publishes the live object, and the caller captured the paths.
    global background  # noqa: PLW0603 - the live object of ADR 0007
    if background_running() or background_alive():
        return True

    background = None
    try:
        stored = read_state(paths)
        profile = _stored_profile(stored)
        manifest = load_engine_manifest()
    except (ManifestError, OSError, ValueError):
        return False
    if profile is None or not core_ready(manifest, profile, stored.done):
        return False

    files = queued_files(manifest, profile, stored.done)
    reused = {file_id: Path(path) for file_id, path in stored.reused.items()}
    plan = plan_update(manifest, profile, stored.downloaded, reused)
    queued = {file.id for file in files}
    plan = replace(plan, download=tuple(file for file in plan.download if file.id not in queued))
    if not files and not plan.download and not plan.delete_after:
        return False
    background = BackgroundDownloads(
        files, paths, updates=plan, idle=engine_idle, unload=free_engine_memory
    )
    return True


def refresh_state() -> None:
    # Writes the state file, so it only runs with online access on.
    paths = engine_paths()
    if not paths.state_file.is_file():
        return
    try:
        manifest = load_engine_manifest()
        stored = read_state(paths)
    except (ManifestError, OSError, ValueError):
        return

    pins = engine_pins(manifest, platform_name())
    sizes = {
        target: (paths.root / target).stat().st_size
        for target, digest in stored.downloaded.items()
        if not digest and (paths.root / target).is_file()
    }

    def change(current: InstallState) -> InstallState:
        adopted = adopt_manifest_hashes(current.downloaded, manifest, sizes)
        return adopt_pins(replace(current, downloaded=adopted), pins)

    if change(stored) != stored:
        update_state(paths, change)


def start_background(paths: EnginePaths) -> bool:
    return prepare_background(paths) and background.start()


def resume_background() -> bool:
    if online():
        refresh_state()
    if not prepare_background(engine_paths()) or not online():
        return False
    return background.start()


def _session_command(paths: EnginePaths) -> Callable[[int], list[str]]:
    def command(port: int) -> list[str]:
        for folder in (paths.input, paths.output, paths.user):
            folder.mkdir(parents=True, exist_ok=True)
        extra_models = session.extra_models if session is not None else None
        arguments = comfy_arguments(paths, port, extra_models)
        return [str(paths.venv_python), str(paths.comfyui / "main.py"), *arguments]

    return command


def bind_session() -> None:
    if session is None:
        return
    paths = engine_paths()
    session.relocate(_session_command(paths), paths.comfyui, paths.log)


def open_session() -> None:
    global session, job  # noqa: PLW0603 - the live objects of ADR 0007
    paths = engine_paths()
    session = EngineSession(_session_command(paths), paths.comfyui, paths.log)
    job = Job()
    atexit.register(session.stop)
    atexit.register(job.abort)
    atexit.register(stop_background)


def close_session() -> None:
    global session, job, background  # noqa: PLW0603 - the live objects of ADR 0007
    stop_background()
    background = None
    atexit.unregister(stop_background)
    if job is not None:
        job.abort()
        job.join(2.0)
        atexit.unregister(job.abort)
    if session is not None:
        session.stop()
        atexit.unregister(session.stop)
    session = None
    job = None
