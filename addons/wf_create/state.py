# The two live objects of the stage: the engine process and the single background job (ADR 0007).
import atexit
import os
import sys
from collections.abc import Callable
from pathlib import Path

import bpy

from . import preferences
from .core.download_queue import core_ready, queued_files
from .core.engine_cli import EnginePaths, comfy_arguments
from .core.install_plan import EngineStatus, InstallState, engine_status, install_steps
from .core.manifest import EngineManifest, ManifestError, Tier, load_manifest
from .core.profiles import Profile
from .runtime.background import BackgroundDownloads
from .runtime.engine import EngineSession
from .runtime.install_state import read_state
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


def load_engine_manifest() -> EngineManifest:
    return load_manifest((Path(__file__).parent / "engine.toml").read_text(encoding="utf-8"))


ENGINE_SUBFOLDER = "WorkFlowEngine"


def default_engine_root() -> Path:
    try:
        return Path(bpy.utils.extension_path_user(__package__, path="engine", create=False))
    except ValueError:
        # Loaded as a plain add-on (development, headless tests): there is no extension folder.
        return Path(bpy.utils.user_resource("CONFIG")) / "wf_create" / "engine"


def engine_root() -> Path:
    chosen = preferences.engine_folder(bpy.context)
    if chosen is None:
        return default_engine_root()
    return chosen / ENGINE_SUBFOLDER


def engine_paths() -> EnginePaths:
    return EnginePaths(engine_root(), windows=os.name == "nt")


def engine_status_for(profile: Profile) -> EngineStatus:
    platform = platform_name()
    if not platform:
        return EngineStatus.NOT_INSTALLED
    paths = engine_paths()
    done = read_state(paths).done
    remaining = install_steps(load_engine_manifest(), profile, platform, done, CORE_TIERS)
    return engine_status(remaining, done)


def online() -> bool:
    return bpy.app.online_access


def background_running() -> bool:
    return background is not None and background.snapshot().running


def stop_background() -> None:
    if background is not None:
        background.stop()


def _stored_profile(stored: InstallState) -> Profile | None:
    try:
        return Profile(stored.profile)
    except ValueError:
        return None


def prepare_background() -> bool:
    global background  # noqa: PLW0603 - the live object of ADR 0007
    if background_running():
        return True

    background = None
    paths = engine_paths()
    try:
        stored = read_state(paths)
        profile = _stored_profile(stored)
        manifest = load_engine_manifest()
    except (ManifestError, OSError, ValueError):
        return False
    if profile is None or not core_ready(manifest, profile, stored.done):
        return False

    files = queued_files(manifest, profile, stored.done)
    if not files:
        return False
    background = BackgroundDownloads(files, paths)
    return True


def start_background() -> bool:
    return prepare_background() and background.start()


def resume_background() -> bool:
    if not prepare_background() or not online():
        return False
    return background.start()


def _session_command(paths: EnginePaths) -> Callable[[int], list[str]]:
    def command(port: int) -> list[str]:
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
    global session, job, background  # noqa: PLW0603 - the live objects of ADR 0007  # noqa: PLW0603 - the live object of ADR 0007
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
