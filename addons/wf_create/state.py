# The live objects of the add-on: the engine process, the single background job (ADR 0007) and the
# readings of a mesh for the screen, which go on beside it (ADR 0012 and 0014).
import atexit
import contextlib
import functools
import os
import sys
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import bpy
import numpy

from .core.download_queue import core_ready, queued_files
from .core.engine_cli import EnginePaths, comfy_arguments
from .core.engine_location import default_engine_root, temporary_folder
from .core.graphs import MeshRequest, image_to_mesh
from .core.install_plan import (
    EngineStatus,
    InstallState,
    engine_status,
    install_steps,
    reused_paths,
)
from .core.manifest import CORE_TIERS, EngineManifest, ManifestError, load_manifest
from .core.mirror import Plane
from .core.model_match import extra_model_paths_yaml
from .core.part_prompts import Suggestion
from .core.parts_graph import PartsRequest, suggest_graph
from .core.profiles import Profile
from .core.quads import TriangleMesh
from .core.refine import refine_graph
from .core.sides import View
from .core.texture_graph import TextureRequest, texture_graph
from .core.tuning import Tuning
from .core.updates import (
    engine_pins,
    plan_update,
    stale_steps,
)
from .core.views import ViewsRequest, views_graph
from .runtime import installer
from .runtime.background import BackgroundDownloads
from .runtime.comfy import ComfyClient
from .runtime.engine import EngineError, EngineSession
from .runtime.fetch import Cancelled
from .runtime.generation import (
    GenerationCancelled,
    MeshResult,
    TextureResult,
    refine_mesh,
    run_mesh,
    run_texture,
)
from .runtime.heat import Heat, HeatTask, Painting, Strokes, paint
from .runtime.install_state import read_state
from .runtime.jobs import Job, JobState, Report
from .runtime.parts import run_parts, run_suggest
from .runtime.retopology import (
    Creases,
    Drawing,
    Quads,
    Retopology,
    find_creases,
    retopologize,
)
from .runtime.views import run_views

RETOPOLOGY_ENGINE = Path(__file__).parent / "quad_engine"
_RETOPOLOGY = "retopology"

session: EngineSession | None = None
job: Job | None = None
heat_job: Job | None = None
crease_job: Job | None = None
background: BackgroundDownloads | None = None


def platform_name() -> str:
    machine = "x86_64"
    if sys.platform == "win32":
        return f"windows-{machine}"
    if sys.platform.startswith("linux"):
        return f"linux-{machine}"
    return ""


@functools.cache
def load_engine_manifest() -> EngineManifest:
    return load_manifest((Path(__file__).parent / "engine.toml").read_text(encoding="utf-8"))


def engine_root() -> Path:
    return default_engine_root(os.name == "nt", os.environ, Path.home())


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


def job_running() -> bool:
    return job is not None and job.snapshot().running


def generation_running(token: str) -> bool:
    if job is None or not token:
        return False
    snapshot = job.snapshot()
    return snapshot.running and snapshot.tag == token


def retopology_job() -> JobState | None:
    # The running or last job, only when it is a retopology.
    snapshot = job.snapshot() if job is not None else None
    return snapshot if snapshot is not None and snapshot.tag == _RETOPOLOGY else None


def background_running() -> bool:
    return background is not None and background.snapshot().running


def background_alive() -> bool:
    return background is not None and background.alive()


def discard_background() -> None:
    global background  # noqa: PLW0603 - the live object of ADR 0007
    background = None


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

    discard_background()
    try:
        stored = read_state(paths)
        profile = _stored_profile(stored)
        manifest = load_engine_manifest()
    except (ManifestError, OSError, ValueError):
        return False
    if profile is None or not core_ready(manifest, profile, stored.done):
        return False

    files = queued_files(manifest, profile, stored.done)
    plan = plan_update(manifest, profile, stored.downloaded, reused_paths(stored))
    queued = {file.id for file in files}
    plan = replace(plan, download=tuple(file for file in plan.download if file.id not in queued))
    if not files and not plan.download and not plan.delete_after:
        return False
    background = BackgroundDownloads(
        files, paths, updates=plan, idle=engine_idle, unload=free_engine_memory
    )
    return True


def start_background(paths: EnginePaths) -> bool:
    return prepare_background(paths) and background.start()


def resume_background() -> bool:
    if not prepare_background(engine_paths()) or not online():
        return False
    return background.start()


def session_command(paths: EnginePaths) -> Callable[[int], list[str]]:
    def command(port: int) -> list[str]:
        for folder in (paths.input, paths.output, paths.user):
            folder.mkdir(parents=True, exist_ok=True)
        extra_models = session.extra_models if session is not None else None
        arguments = comfy_arguments(paths, port, extra_models)
        return [str(paths.venv_python), str(paths.comfyui / "main.py"), *arguments]

    return command


_NOT_READY = {
    EngineStatus.NOT_INSTALLED: "The engine is not installed yet. Install it first.",
    EngineStatus.PARTIAL: "The engine install is not finished. Resume the install first.",
}
_BUSY = "Another engine task is already running."


def _write_extra_models(paths: EnginePaths, manifest: EngineManifest) -> Path | None:
    reused = reused_paths(read_state(paths))
    text = extra_model_paths_yaml(reused, {model.id: model.target for model in manifest.models})
    if not text:
        paths.extra_paths_file.unlink(missing_ok=True)
        return None
    paths.extra_paths_file.write_text(text, encoding="utf-8")
    return paths.extra_paths_file


def _prepare_engine(profile: Profile) -> str | None:
    # Returns a note for the user when reused model files vanished but the install is still whole.
    paths = engine_paths()
    dropped = installer.validate_reused(paths)
    status = engine_status_for(profile)
    manifest = load_engine_manifest()

    note = None
    if dropped:
        names = ", ".join(dropped)
        if status is not EngineStatus.INSTALLED:
            raise RuntimeError(
                f"Model files you already had are gone or changed ({names}). "
                "Run Resume Install to download them."
            )
        note = (
            f"Model files you already had are gone or changed ({names}); "
            "they will be downloaded on the next install."
        )
    if status is not EngineStatus.INSTALLED:
        raise RuntimeError(_NOT_READY[status])

    if session.running():
        return note
    try:
        session.extra_models = _write_extra_models(paths, manifest)
    except OSError as error:
        raise RuntimeError(f"Could not write the model folder list: {error}") from error
    return note


def warm_up_engine(profile: Profile) -> bool:
    # Starts the engine as soon as the canvas opens, so Generate does not wait for it; a run that
    # starts meanwhile waits on the same session start instead of being refused.
    if session is None or session.running() or job_running():
        return False
    try:
        _prepare_engine(profile)
    except RuntimeError:
        return False
    engine = session

    def start() -> None:
        with contextlib.suppress(Exception):
            engine.start(lambda: session is not engine)

    threading.Thread(target=start, daemon=True).start()
    return True


def launch_engine(profile: Profile) -> str | None:
    note = _prepare_engine(profile)
    engine = session

    def work(report: Report, cancelled: Cancelled) -> None:
        report(0.0, "Starting the engine")
        engine.start(cancelled)

    if not job.start(work):
        raise RuntimeError(_BUSY)
    return note


@dataclass
class Run[T]:
    # Written once by the worker before the job ends, read by the main thread after it ends.
    result: T | None = None


_RUNS = "wf_create"


def run_folder(token: str) -> str:
    # One engine output folder per run: the mesh to paint goes in, the engine's files come out.
    return f"{_RUNS}/{token}/"


def runs_folder() -> Path:
    return engine_paths().output / _RUNS


def export_folder(token: str) -> Path:
    return engine_paths().output / run_folder(token)


def start_generation(  # noqa: PLR0913 - the run's inputs plus the job's tag
    request: MeshRequest,
    image: Path,
    profile: Profile,
    token: str,
    views: tuple[Path, ...] = (),
    *,
    shape_only: bool = False,
) -> tuple[Run[MeshResult], str | None]:
    # Shaping alone is the first half of a refined 3D card, so Play can shape every card before
    # refining any.
    graph = image_to_mesh(request)
    refine = refine_graph(request, os.sep) if request.refine and not shape_only else None
    return _start_run(
        token,
        profile,
        image,
        lambda client, root, report, cancelled: run_mesh(
            client,
            graph,
            image,
            root,
            report,
            cancelled,
            refine=refine,
            views=views,
        ),
    )


def start_refine(  # noqa: PLR0913 - the refine's inputs plus the job's tag
    request: MeshRequest,
    image: Path,
    shaped: MeshResult,
    profile: Profile,
    token: str,
    *,
    free: bool,
) -> tuple[Run[MeshResult], str | None]:
    graph = refine_graph(request, os.sep)
    return _start_run(
        token,
        profile,
        image,
        lambda client, root, report, cancelled: refine_mesh(
            client, graph, image, shaped, root, report, cancelled, free=free
        ),
    )


def start_texture(
    request: TextureRequest, mesh: Path, image: Path | None, profile: Profile, token: str
) -> tuple[Run[TextureResult], str | None]:
    graph = texture_graph(request)
    return _start_run(
        token,
        profile,
        image,
        lambda client, root, report, cancelled: run_texture(
            client, graph, mesh, image, root, report, cancelled
        ),
    )


def start_parts(
    request: PartsRequest, image: Path, profile: Profile, token: str
) -> tuple[Run[list[list[Path]]], str | None]:
    return _start_run(
        token,
        profile,
        image,
        lambda client, root, report, cancelled: run_parts(
            client, request, image, root, report, cancelled
        ),
    )


def start_views(
    request: ViewsRequest, image: Path, profile: Profile, token: str
) -> tuple[Run[dict[View, Path]], str | None]:
    graph = views_graph(request)
    return _start_run(
        token,
        profile,
        image,
        lambda client, root, report, cancelled: run_views(
            client, graph, image, root, report, cancelled
        ),
    )


def start_suggest(image: Path, profile: Profile, token: str) -> tuple[Run[Suggestion], str | None]:
    graph = suggest_graph()
    return _start_run(
        token,
        profile,
        image,
        lambda client, root, report, cancelled: run_suggest(
            client, graph, image, report, cancelled
        ),
    )


def _start_run[T](
    token: str,
    profile: Profile,
    image: Path | None,
    runner: Callable[[ComfyClient, Path, Report, Cancelled], T],
) -> tuple[Run[T], str | None]:
    # The token tags the job, so only the card that holds it shows its progress or cancels it.
    if job_running():
        raise RuntimeError(_BUSY)
    if image is not None and not image.is_file():
        raise RuntimeError(f"The image file is missing: {image}.")
    note = _prepare_engine(profile)
    engine = session
    output_root = engine_paths().output
    run: Run[T] = Run()

    def work(report: Report, cancelled: Cancelled) -> None:
        if not engine.running():
            report(0.0, "Starting the engine")
        port = engine.start(cancelled)
        result = runner(ComfyClient(port), output_root, report, cancelled)
        # A cancel that arrives while the files are fetched still means nothing is imported.
        if cancelled():
            raise GenerationCancelled("Generation cancelled.")
        run.result = result

    if not job.start(work, tag=token):
        raise RuntimeError(_BUSY)
    return run, note


def _background_blender() -> tuple[str, ...]:
    # Without the user's add-ons and startup file. The bpy module of the tests has no program.
    if not bpy.app.binary_path:
        return (sys.executable,)
    options = ("--background", "--factory-startup", "--python-exit-code", "1", "--python")
    return (bpy.app.binary_path, *options)


def start_retopology(  # noqa: PLR0913 - the mesh and what the user asked for
    points: numpy.ndarray,
    triangles: numpy.ndarray,
    target_quads: int,
    planes: tuple[Plane, ...] = (),
    *,
    detail: float = 0.0,
    relief: float = 0.0,
    heat: Heat | None = None,
    rebuilt: TriangleMesh | None = None,
    strokes: Strokes | None = None,
    drawing: Drawing | None = None,
    tuning: Tuning,
) -> Run[Quads]:
    task = Retopology(
        points,
        triangles,
        target_quads,
        _background_blender(),
        RETOPOLOGY_ENGINE,
        _work_folder("retopology"),
        planes,
        detail,
        relief,
        heat,
        rebuilt,
        strokes,
        drawing,
        tuning,
    )
    run: Run[Quads] = Run()

    def work(report: Report, cancelled: Cancelled) -> None:
        run.result = retopologize(task, report, cancelled)

    if not job.start(work, tag=_RETOPOLOGY):
        raise RuntimeError(_BUSY)
    return run


def start_creases(  # noqa: PLR0913 - the mesh and what the user asked for
    points: numpy.ndarray,
    triangles: numpy.ndarray,
    target_quads: int,
    planes: tuple[Plane, ...],
    *,
    tuning: Tuning,
    heat: Heat | None = None,
    rebuilt: TriangleMesh | None = None,
) -> Run[Creases] | None:
    # None while others are being read.
    task = Retopology(
        points,
        triangles,
        target_quads,
        _background_blender(),
        RETOPOLOGY_ENGINE,
        _work_folder("creases"),
        planes,
        heat=heat,
        rebuilt=rebuilt,
        tuning=tuning,
    )
    run: Run[Creases] = Run()

    def work(report: Report, cancelled: Cancelled) -> None:
        run.result = find_creases(task, report, cancelled)

    return run if crease_job.start(work) else None


def start_heat(
    points: numpy.ndarray,
    triangles: numpy.ndarray,
    places: numpy.ndarray,
    facing: numpy.ndarray,
    known: Heat | None,
) -> Run[Painting] | None:
    # None while another map is being read.
    blender, folder = _background_blender(), _work_folder("heat")
    task = HeatTask(points, triangles, places, facing, blender, folder, known)
    run: Run[Painting] = Run()

    def work(_report: Report, cancelled: Cancelled) -> None:
        run.result = paint(task, cancelled)

    return run if heat_job.start(work) else None


def _work_folder(name: str) -> Path:
    return temporary_folder(engine_root()) / f"{name}-{uuid.uuid4().hex}"


def open_session() -> None:
    global session, job, heat_job, crease_job  # noqa: PLW0603 - the live objects of ADR 0007
    paths = engine_paths()
    session = EngineSession(session_command(paths), paths.comfyui, paths.log)
    job, heat_job, crease_job = Job(), Job(), Job()
    atexit.register(session.stop)
    atexit.register(job.abort)
    atexit.register(heat_job.abort)
    atexit.register(crease_job.abort)
    atexit.register(stop_background)


def close_session() -> None:
    global session, job, heat_job, crease_job  # noqa: PLW0603 - the live objects of ADR 0007
    stop_background()
    discard_background()
    atexit.unregister(stop_background)
    for running in (job, heat_job, crease_job):
        if running is not None:
            running.abort()
            running.join(2.0)
            atexit.unregister(running.abort)
    if session is not None:
        session.stop()
        atexit.unregister(session.stop)
    session = None
    job = heat_job = crease_job = None
