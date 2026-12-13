from pathlib import Path

import bpy
from bpy.props import EnumProperty, StringProperty

from .core.profiles import Profile

_OVERRIDE_ITEMS = (
    ("AUTO", "Automatic", "Pick the profile from the detected GPU"),
    *(
        (profile.value, profile.value.capitalize(), f"Always use {profile.value.lower()}")
        for profile in Profile
    ),
)


class WF_CREATE_AP_preferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    profile_override: EnumProperty(
        name="Profile",
        description="Force a model profile instead of choosing it from the GPU",
        items=_OVERRIDE_ITEMS,
        default="AUTO",
    )
    engine_folder: StringProperty(
        name="Engine Folder",
        description="Where the engine and its models are installed; empty uses the default",
        subtype="DIR_PATH",
        default="",
    )
    extra_models_folder: StringProperty(
        name="Extra Models Folder",
        description="A folder with ComfyUI models the engine may read in place",
        subtype="DIR_PATH",
        default="",
    )

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        layout.prop(self, "profile_override")
        layout.prop(self, "engine_folder")
        layout.prop(self, "extra_models_folder")


def addon_preferences(context: bpy.types.Context) -> WF_CREATE_AP_preferences | None:
    entry = context.preferences.addons.get(__package__)
    return entry.preferences if entry is not None else None


def profile_override(context: bpy.types.Context) -> Profile | None:
    preferences = addon_preferences(context)
    if preferences is None or preferences.profile_override == "AUTO":
        return None
    return Profile(preferences.profile_override)


def engine_folder(context: bpy.types.Context) -> Path | None:
    preferences = addon_preferences(context)
    if preferences is None or not preferences.engine_folder:
        return None
    return Path(bpy.path.abspath(preferences.engine_folder))


def extra_models_folder(context: bpy.types.Context) -> Path | None:
    preferences = addon_preferences(context)
    if preferences is None or not preferences.extra_models_folder:
        return None
    return Path(bpy.path.abspath(preferences.extra_models_folder))


classes = (WF_CREATE_AP_preferences,)
register, unregister = bpy.utils.register_classes_factory(classes)
