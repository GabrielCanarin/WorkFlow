import functools
import shutil

import bpy

from .. import completion, detection, preferences, properties, state
from ..core.engine_cli import EnginePaths
from ..core.install_plan import (
    BYTES_PER_GB,
    ENGINE_HEADROOM_BYTES,
    required_bytes,
    reused_paths,
)
from ..core.manifest import CORE_TIERS, EngineManifest, files_for
from ..core.profiles import Profile
from ..core.requirements import DISK, Level, install_allowed
from ..runtime import discover, installer, machine
from ..runtime.fetch import Cancelled
from ..runtime.install_state import read_state
from ..runtime.jobs import JobState, Outcome, Report


def _check_requirements(context: bpy.types.Context) -> None:
    settings = context.window_manager.wf_create
    # The disk is left to _check_disk, which counts what is already there.
    findings = [each for each in properties.stored_findings(settings) if each.item != DISK]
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
    # Model files the user already had are used where they are, so they take no new space.
    reused = reused_paths(read_state(paths))
    present |= {
        file.target: file.size for file in files if file.id in reused and reused[file.id].is_file()
    }
    needed = required_bytes(files, present)
    free = shutil.disk_usage(machine.nearest_existing(paths.root)).free
    if free >= needed:
        return
    raise RuntimeError(
        f"Not enough disk space for the {profile.value.capitalize()} profile: "
        f"{needed / BYTES_PER_GB:.0f} GB needed "
        f"(downloads plus {ENGINE_HEADROOM_BYTES / BYTES_PER_GB:.0f} GB for the Python "
        f"environment), {free / BYTES_PER_GB:.1f} GB free. Nothing was downloaded."
    )


def _preflight(context: bpy.types.Context) -> tuple[EngineManifest, Profile, str]:
    if not state.online():
        raise RuntimeError(
            "Allow Online Access in Preferences > System > Network to install the engine."
        )
    platform = state.platform_name()
    if not platform:
        raise RuntimeError("This platform is not supported: the engine runs on Windows and Linux.")

    if state.session is not None and state.session.running():
        raise RuntimeError("Stop the engine before installing.")
    if state.background_running():
        raise RuntimeError("Stop the background downloads before installing.")

    profile = detection.check_machine(context)
    _check_requirements(context)
    manifest = state.load_engine_manifest()
    _check_disk(manifest, profile, platform)
    return manifest, profile, platform


def _start_background_after(paths: EnginePaths, finished: JobState) -> None:
    if finished.outcome is Outcome.DONE:
        state.start_background(paths)


class WF_CREATE_OT_install_engine(bpy.types.Operator):
    bl_idname = "wf_create.install_engine"
    bl_label = "Install Engine"
    bl_description = "Download and install the local AI engine and its core models"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return (
            state.session is not None
            and not state.job_running()
            and not state.session.running()
            and not state.background_running()
        )

    def execute(self, context: bpy.types.Context) -> set[str]:
        return {"FINISHED"} if self._start(context) else {"CANCELLED"}

    def _start(self, context: bpy.types.Context) -> bool:
        try:
            manifest, profile, platform = _preflight(context)
        except (RuntimeError, ValueError, OSError) as error:
            self.report({"ERROR"}, str(error))
            return False

        paths = state.engine_paths()

        run = installer.SubprocessRunner(paths.log)
        extra = preferences.extra_model_folders(context)

        def work(report: Report, cancelled: Cancelled) -> None:
            roots = tuple(discover.machine_roots(extra))
            request = installer.InstallRequest(
                manifest, profile, paths, platform, CORE_TIERS, roots
            )
            installer.install(request, run, report, cancelled)

        if not state.job.start(work, abort=run.stop):
            self.report({"ERROR"}, "Another engine task is already running.")
            return False
        completion.watch(functools.partial(_start_background_after, paths))
        return True
