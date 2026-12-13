import bpy

from .. import preferences, state
from ..core.install_plan import required_bytes
from ..core.manifest import ManifestError, files_for
from ..core.profiles import Profile, pick_profile
from ..runtime import gpu
from ..state import CORE_TIERS

_BYTES_PER_GB = 1024**3


def _disk_needed_gb(profile: Profile) -> float:
    platform = state.platform_name()
    if not platform:
        return 0.0
    try:
        files = files_for(state.load_engine_manifest(), profile, platform, CORE_TIERS)
    except (ManifestError, OSError):
        return 0.0
    return required_bytes(files, {}) / _BYTES_PER_GB


def apply_detection(context: bpy.types.Context) -> Profile:
    gpus = gpu.query_gpus()
    profile, reason = pick_profile(gpus)
    override = preferences.profile_override(context)
    if override is not None:
        profile, reason = override, f"{reason}; forced to {override.value.capitalize()}"

    settings = context.window_manager.wf_create
    settings.profile = profile.value
    settings.profile_reason = reason
    settings.gpu_found = bool(gpus)
    settings.disk_needed_gb = _disk_needed_gb(profile)
    settings.detected = True
    return profile


class WF_CREATE_OT_detect_profile(bpy.types.Operator):
    bl_idname = "wf_create.detect_profile"
    bl_label = "Detect GPU"
    bl_description = "Check the NVIDIA GPU and choose the model profile for this machine"

    def execute(self, context: bpy.types.Context) -> set[str]:
        profile = apply_detection(context)
        self.report({"INFO"}, context.window_manager.wf_create.profile_reason or profile.value)
        return {"FINISHED"}
