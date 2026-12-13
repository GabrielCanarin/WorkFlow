# The two live objects of the stage: the engine process and the single background job (ADR 0007).
import atexit
import os
import sys
from pathlib import Path

import bpy

from .core.engine_cli import EnginePaths, comfy_arguments
from .core.manifest import EngineManifest, load_manifest
from .runtime.engine import EngineSession
from .runtime.jobs import Job

session: EngineSession | None = None
job: Job | None = None
extra_models: Path | None = None


def platform_name() -> str:
    machine = "x86_64"
    if sys.platform == "win32":
        return f"windows-{machine}"
    if sys.platform.startswith("linux"):
        return f"linux-{machine}"
    return ""


def load_engine_manifest() -> EngineManifest:
    return load_manifest((Path(__file__).parent / "engine.toml").read_text(encoding="utf-8"))


def engine_root() -> Path:
    try:
        return Path(bpy.utils.extension_path_user(__package__, path="engine", create=False))
    except ValueError:
        # Loaded as a plain add-on (development, headless tests): there is no extension folder.
        return Path(bpy.utils.user_resource("CONFIG")) / "wf_create" / "engine"


def engine_paths() -> EnginePaths:
    return EnginePaths(engine_root(), windows=os.name == "nt")


def engine_installed() -> bool:
    paths = engine_paths()
    return paths.venv_python.is_file() and (paths.comfyui / "main.py").is_file()


def open_session() -> None:
    global session, job  # noqa: PLW0603 - the live objects of ADR 0007
    paths = engine_paths()

    def command(port: int) -> list[str]:
        arguments = comfy_arguments(paths, port, extra_models)
        return [str(paths.venv_python), str(paths.comfyui / "main.py"), *arguments]

    session = EngineSession(command, paths.comfyui, paths.log)
    job = Job()
    atexit.register(session.stop)
    atexit.register(job.abort)


def close_session() -> None:
    global session, job, extra_models  # noqa: PLW0603 - the live objects of ADR 0007
    if job is not None:
        job.abort()
        job.join(2.0)
        atexit.unregister(job.abort)
    if session is not None:
        session.stop()
        atexit.unregister(session.stop)
    session = None
    job = None
    extra_models = None
