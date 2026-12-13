# The two live objects of the stage: the engine process and the single background job (ADR 0007).
import atexit
import os
import sys
from collections.abc import Callable
from pathlib import Path

import bpy

from . import preferences
from .core.engine_cli import EnginePaths, comfy_arguments
from .core.install_plan import EngineStatus, engine_status, install_steps, load_state
from .core.manifest import EngineManifest, Tier, load_manifest
from .core.profiles import Profile
from .runtime.engine import EngineSession
from .runtime.jobs import Job

session: EngineSession | None = None
job: Job | None = None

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
    done = frozenset()
    if paths.state_file.is_file():
        done = load_state(paths.state_file.read_text(encoding="utf-8")).done
    remaining = install_steps(load_engine_manifest(), profile, platform, done, CORE_TIERS)
    return engine_status(remaining, done)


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


def close_session() -> None:
    global session, job  # noqa: PLW0603 - the live objects of ADR 0007
    if job is not None:
        job.abort()
        job.join(2.0)
        atexit.unregister(job.abort)
    if session is not None:
        session.stop()
        atexit.unregister(session.stop)
    session = None
    job = None
