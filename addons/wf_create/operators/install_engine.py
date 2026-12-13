import functools
import shutil
from collections.abc import Callable

import bpy

from .. import preferences, properties, state
from ..core.engine_cli import EnginePaths
from ..core.install_plan import ENGINE_HEADROOM_BYTES, required_bytes
from ..core.manifest import EngineManifest, files_for
from ..core.profiles import Profile
from ..core.requirements import Level, install_allowed
from ..runtime import discover, installer, machine
from ..runtime.fetch import Cancelled
from ..runtime.jobs import Report
from ..state import CORE_TIERS
from .detect_profile import apply_detection
from .job_modal import JobModal

_BYTES_PER_GB = 1024**3
_POLL_SECONDS = 0.5


def _online() -> bool:
    return state.online()


def _platform() -> str:
    return state.platform_name()


def _schedule(callback: Callable[[], float | None]) -> None:
    bpy.app.timers.register(callback, first_interval=_POLL_SECONDS)


def _publish_background(paths: EnginePaths) -> float | None:
    # The worker never touches bpy or the live objects: the queue is built here, on the main thread.
    if state.job is None:
        return None
    snapshot = state.job.snapshot()
    if snapshot.running:
        return _POLL_SECONDS
    if snapshot.error is None and snapshot.message == "Done":
        state.start_background(paths)
    return None


def _check_requirements(context: bpy.types.Context) -> None:
    settings = context.window_manager.wf_create
    findings = properties.stored_findings(settings)
    if install_allowed(findings, settings.accept_below_minimum):
        return
    below = ", ".join(f.item for f in findings if f.level is Level.BELOW_MINIMUM)
    raise RuntimeError(
        f'This computer is below the minimum requirements ({below}). Tick "I understand it may '
        'not work" to install anyway. Nothing was downloaded.'
    )


def _check_disk(manifest: EngineManifest, profile: Profile, platform: str) -> None:
    paths = state.engine_paths()
    files = files_for(manifest, profile, platform, CORE_TIERS)
    present = {
        file.target: (paths.root / file.target).stat().st_size
        for file in files
        if (paths.root / file.target).is_file()
    }
    needed = required_bytes(files, present)
    free = shutil.disk_usage(machine.nearest_existing(paths.root)).free
    if free >= needed:
        return
    raise RuntimeError(
        f"Not enough disk space for the {profile.value.capitalize()} profile: "
        f"{needed / _BYTES_PER_GB:.0f} GB needed "
        f"(downloads plus {ENGINE_HEADROOM_BYTES / _BYTES_PER_GB:.0f} GB for the Python "
        f"environment), {free / _BYTES_PER_GB:.1f} GB free. Nothing was downloaded."
    )


def _preflight(context: bpy.types.Context) -> tuple[EngineManifest, Profile, str]:
    if not _online():
        raise RuntimeError(
            "Allow Online Access in Preferences > System > Network to install the engine."
        )
    problem = preferences.engine_folder_problem(context)
    if problem is not None:
        raise RuntimeError(problem)
    platform = _platform()
    if not platform:
        raise RuntimeError("This platform is not supported: the engine runs on Windows and Linux.")

    if state.session is not None and state.session.running():
        raise RuntimeError("Stop the engine before installing.")
    if state.background_running():
        raise RuntimeError("Stop the background downloads before installing.")

    profile = apply_detection(context)
    _check_requirements(context)
    manifest = state.load_engine_manifest()
    _check_disk(manifest, profile, platform)
    return manifest, profile, platform


class WF_CREATE_OT_install_engine(bpy.types.Operator, JobModal):
    bl_idname = "wf_create.install_engine"
    bl_label = "Install Engine"
    bl_description = "Download and install the local AI engine and its core models"

    done_message = "Engine installed"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return (
            state.job is not None
            and state.session is not None
            and not state.job.snapshot().running
            and not state.session.running()
            and not state.background_running()
        )

    def execute(self, context: bpy.types.Context) -> set[str]:
        return {"FINISHED"} if self._start(context) else {"CANCELLED"}

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if not self._start(context):
            return {"CANCELLED"}
        return self.begin_modal(context)

    def _start(self, context: bpy.types.Context) -> bool:
        try:
            manifest, profile, platform = _preflight(context)
        except (RuntimeError, ValueError, OSError) as error:
            self.report({"ERROR"}, str(error))
            return False

        paths = state.engine_paths()

        run = installer.subprocess_runner(paths.log)
        extra = preferences.extra_model_folders(context)

        def work(report: Report, cancelled: Cancelled) -> None:
            roots = discover.machine_roots(extra)
            installer.install(
                manifest, profile, paths, platform, run, report, cancelled, CORE_TIERS, roots
            )

        if not state.job.start(work, abort=run.stop):
            self.report({"ERROR"}, "Another engine task is already running.")
            return False
        _schedule(functools.partial(_publish_background, paths))
        return True
