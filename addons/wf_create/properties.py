# Machine detection lives on the WindowManager so it is never saved into the .blend file.
import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, PointerProperty, StringProperty

from .core.profiles import Profile


class WF_CREATE_PG_settings(bpy.types.PropertyGroup):
    profile: EnumProperty(
        name="Profile",
        description="Model profile chosen for this machine",
        items=tuple((profile.value, profile.value.capitalize(), "") for profile in Profile),
        default=Profile.LIGHT.value,
    )
    profile_reason: StringProperty(
        name="Reason",
        description="Why this profile was chosen",
        default="",
    )
    gpu_found: BoolProperty(
        name="NVIDIA GPU Found",
        description="Whether nvidia-smi reported a GPU the last time it was checked",
        default=False,
    )
    disk_needed_gb: FloatProperty(
        name="Disk Needed",
        description="Disk space the install needs for this profile, in GB",
        default=0.0,
        min=0.0,
        unit="NONE",
    )
    detected: BoolProperty(
        name="Detected",
        description="Whether the GPU was checked in this session",
        default=False,
    )


classes = (WF_CREATE_PG_settings,)
_register_classes, _unregister_classes = bpy.utils.register_classes_factory(classes)


def register() -> None:
    _register_classes()
    bpy.types.WindowManager.wf_create = PointerProperty(type=WF_CREATE_PG_settings)


def unregister() -> None:
    del bpy.types.WindowManager.wf_create
    _unregister_classes()
