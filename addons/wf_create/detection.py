# Machine check and engine status: measured on a worker thread, published by a main-thread timer.
import threading
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import bpy

from . import preferences, properties, redraw, state
from .core.install_plan import BYTES_PER_GB
from .core.manifest import CORE_TIERS, ManifestError, RemoteFile, bytes_needed, files_for
from .core.profiles import Profile, pick_profile
from .core.requirements import Machine, check
from .runtime import discover, machine

_FIRST_CHECK_SECONDS = 0.5
_POLL_SECONDS = 0.2
_JOIN_SECONDS = 2.0
# uv resolves Python, PyTorch and the ComfyUI requirements, so the manifest cannot size them.
_ENGINE_PACKAGES_GB = 2.5


@dataclass(frozen=True)
class MachineReport:
    machine: Machine
    profile: Profile
    present: frozenset[str] = frozenset()


class _Check:
    def __init__(self, work: Callable[[], MachineReport]) -> None:
        self.report: MachineReport | None = None
        self.thread = threading.Thread(target=self._run, args=(work,), daemon=True)
        self.thread.start()

    def _run(self, work: Callable[[], MachineReport]) -> None:
        self.report = work()


# The one check in flight (ADR 0007): the worker fills it, only the poll timer reads it back.
_check: _Check | None = None


def _files(profile: Profile) -> list[RemoteFile]:
    platform = state.platform_name()
    if not platform:
        return []
    try:
        return files_for(state.load_engine_manifest(), profile, platform, CORE_TIERS)
    except (ManifestError, OSError):
        return []


def _present_models(profile: Profile, extra_folders: list[Path]) -> frozenset[str]:
    models = [file for file in _files(profile) if file.target.startswith("ComfyUI/models/")]
    try:
        roots = discover.machine_roots(extra_folders)
        return frozenset(discover.likely_present(roots, models))
    except OSError:
        return frozenset()


def _download_gb(profile: Profile, present: frozenset[str]) -> float:
    files = _files(profile)
    if not files:
        return 0.0
    remaining = [file for file in files if file.id not in present]
    return _ENGINE_PACKAGES_GB + bytes_needed(remaining, {}) / BYTES_PER_GB


def _measure(override: Profile | None) -> MachineReport:
    described = machine.describe_machine(state.engine_root())
    return MachineReport(described, override or pick_profile(list(described.gpus)))


def _inspect(override: Profile | None, extra_folders: list[Path]) -> MachineReport:
    report = _measure(override)
    return MachineReport(
        report.machine, report.profile, _present_models(report.profile, extra_folders)
    )


def _store(context: bpy.types.Context, report: MachineReport) -> None:
    settings = context.window_manager.wf_create
    settings.profile = report.profile.value
    properties.store_findings(settings, check(report.machine))
    settings.detected = True


def check_machine(context: bpy.types.Context) -> Profile:
    report = _measure(preferences.profile_override(context))
    _store(context, report)
    return report.profile


def refresh_engine(context: bpy.types.Context) -> None:
    # The panel only reads these values: the state file is read here, never inside draw().
    settings = context.window_manager.wf_create
    try:
        settings.engine_status = state.engine_status_for(Profile(settings.profile)).value
    except (ValueError, OSError):
        settings.engine_status = state.EngineStatus.NOT_INSTALLED.value
    settings.update_available = state.engine_update_available()
    redraw.redraw_all()


def publish_check() -> float | None:
    # Main thread only: the worker never touches bpy, this is the one place its result is stored.
    global _check  # noqa: PLW0603 - the pending check of ADR 0007
    pending = _check
    if pending is None:
        return None
    alive = pending.thread.is_alive()
    report = pending.report
    if report is None:
        if alive:
            return _POLL_SECONDS
        _check = None
        return None

    _check = None
    _store(bpy.context, report)
    bpy.context.window_manager.wf_create.download_gb = _download_gb(report.profile, report.present)
    refresh_engine(bpy.context)
    return None


def detect_once() -> None:
    # nvidia-smi and the model-folder walk can take a while, so they run on a thread.
    global _check  # noqa: PLW0603 - the pending check of ADR 0007
    if _check is None:
        override = preferences.profile_override(bpy.context)
        folders = preferences.extra_model_folders(bpy.context)
        _check = _Check(partial(_inspect, override, folders))
    _schedule(publish_check, _POLL_SECONDS)


def _schedule(callback: Callable[[], object], first_interval: float) -> None:
    # Blender drops non-persistent timers when it loads the startup file after add-ons register.
    if not bpy.app.timers.is_registered(callback):
        bpy.app.timers.register(callback, first_interval=first_interval, persistent=True)


@bpy.app.handlers.persistent
def on_file_loaded(*_args: object) -> None:
    _schedule(detect_once, _FIRST_CHECK_SECONDS)


def register() -> None:
    _schedule(detect_once, _FIRST_CHECK_SECONDS)
    if on_file_loaded not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(on_file_loaded)


def unregister() -> None:
    global _check  # noqa: PLW0603 - the pending check of ADR 0007
    if on_file_loaded in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(on_file_loaded)
    for timer in (detect_once, publish_check):
        if bpy.app.timers.is_registered(timer):
            bpy.app.timers.unregister(timer)
    if _check is not None:
        _check.thread.join(_JOIN_SECONDS)
        _check = None
