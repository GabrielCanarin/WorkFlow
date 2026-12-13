# Machine check and engine status, run once after load and again before an install.
import bpy

from . import preferences, properties, redraw, state
from .core.manifest import ManifestError, bytes_needed, files_for
from .core.profiles import Profile, pick_profile
from .core.requirements import check
from .runtime import discover, machine
from .state import CORE_TIERS

_FIRST_CHECK_SECONDS = 0.5
_BYTES_PER_GB = 1024**3
# uv resolves Python, PyTorch and the ComfyUI requirements, so the manifest cannot size them.
_ENGINE_PACKAGES_GB = 2.5


def _download_gb(profile: Profile, context: bpy.types.Context) -> float:
    platform = state.platform_name()
    if not platform:
        return 0.0
    try:
        files = files_for(state.load_engine_manifest(), profile, platform, CORE_TIERS)
    except (ManifestError, OSError):
        return 0.0
    models = [file for file in files if file.target.startswith("ComfyUI/models/")]
    try:
        roots = discover.machine_roots(preferences.extra_model_folders(context))
        present = discover.likely_present(roots, models)
    except OSError:
        present = set()
    remaining = [file for file in files if file.id not in present]
    return _ENGINE_PACKAGES_GB + bytes_needed(remaining, {}) / _BYTES_PER_GB


def apply_detection(context: bpy.types.Context) -> Profile:
    described = machine.describe_machine(state.engine_root())
    gpus = list(described.gpus)
    profile, reason = pick_profile(gpus)
    override = preferences.profile_override(context)
    if override is not None:
        profile, reason = override, f"{reason}; forced to {override.value.capitalize()}"

    settings = context.window_manager.wf_create
    settings.profile = profile.value
    settings.profile_reason = reason
    settings.gpu_found = bool(gpus)
    properties.store_findings(settings, check(described))
    settings.download_gb = _download_gb(profile, context)
    settings.detected = True
    refresh_engine(context)
    return profile


def refresh_engine(context: bpy.types.Context) -> None:
    # The panel only reads these values: the state file is read here, never inside draw().
    settings = context.window_manager.wf_create
    try:
        settings.engine_status = state.engine_status_for(Profile(settings.profile)).value
    except (ValueError, OSError):
        settings.engine_status = state.EngineStatus.NOT_INSTALLED.value
    settings.update_available = state.engine_update_available()
    redraw.redraw_all()


def detect_once() -> None:
    # nvidia-smi can take a moment, so this runs from a timer and never from draw().
    apply_detection(bpy.context)


def _schedule() -> None:
    # Blender drops non-persistent timers when it loads the startup file after add-ons register.
    if not bpy.app.timers.is_registered(detect_once):
        bpy.app.timers.register(detect_once, first_interval=_FIRST_CHECK_SECONDS, persistent=True)


@bpy.app.handlers.persistent
def on_file_loaded(*_args: object) -> None:
    _schedule()


def register() -> None:
    _schedule()
    if on_file_loaded not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(on_file_loaded)


def unregister() -> None:
    if on_file_loaded in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(on_file_loaded)
    if bpy.app.timers.is_registered(detect_once):
        bpy.app.timers.unregister(detect_once)
