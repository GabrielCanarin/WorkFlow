import os
from pathlib import Path

import bpy
from bpy.props import CollectionProperty, EnumProperty, StringProperty

from .core.profiles import Profile

_OVERRIDE_ITEMS = (
    ("AUTO", "Automatic", "Pick the profile from the detected GPU"),
    *(
        (profile.value, profile.value.capitalize(), f"Always use {profile.value.lower()}")
        for profile in Profile
    ),
)


class WF_CREATE_PG_model_folder(bpy.types.PropertyGroup):
    path: StringProperty(
        name="Folder",
        description="A folder with ComfyUI models the engine may read in place",
        subtype="DIR_PATH",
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
    extra_model_folders: CollectionProperty(type=WF_CREATE_PG_model_folder)

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        layout.prop(self, "profile_override")
        layout.prop(self, "engine_folder")
        box = layout.box()
        box.label(text="Extra folders to look for models")
        for index, folder in enumerate(self.extra_model_folders):
            row = box.row()
            row.prop(folder, "path", text="")
            remove = row.operator("wf_create.remove_model_folder", text="", icon="X")
            remove.index = index
        box.operator("wf_create.add_model_folder", icon="ADD")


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
    return Path(bpy.path.abspath(os.path.expanduser(preferences.engine_folder)))  # noqa: PTH111


def engine_folder_problem(context: bpy.types.Context) -> str | None:
    chosen = engine_folder(context)
    if chosen is None or chosen.is_absolute():
        return None
    return (
        f'The engine folder must be an absolute path (for example "D:\\Models"), got "{chosen}". '
        "Nothing was downloaded."
    )


def extra_model_folders(context: bpy.types.Context) -> list[Path]:
    preferences = addon_preferences(context)
    if preferences is None:
        return []
    return [
        Path(bpy.path.abspath(entry.path))
        for entry in preferences.extra_model_folders
        if entry.path
    ]


classes = (WF_CREATE_PG_model_folder, WF_CREATE_AP_preferences)
register, unregister = bpy.utils.register_classes_factory(classes)
