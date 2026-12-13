import bpy
from bpy.props import IntProperty, StringProperty

from .. import preferences


class WF_CREATE_OT_add_model_folder(bpy.types.Operator):
    bl_idname = "wf_create.add_model_folder"
    bl_label = "Add Folder"
    bl_description = "Also look for ready-made models in this folder; files stay where they are"
    bl_options = {"INTERNAL"}

    directory: StringProperty(subtype="DIR_PATH")

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        entry = preferences.addon_preferences(context)
        if entry is None or not self.directory:
            return {"CANCELLED"}
        entry.extra_model_folders.add().path = self.directory
        return {"FINISHED"}


class WF_CREATE_OT_remove_model_folder(bpy.types.Operator):
    bl_idname = "wf_create.remove_model_folder"
    bl_label = "Remove Folder"
    bl_description = "Stop looking for models in this folder; its files are not touched"
    bl_options = {"INTERNAL"}

    index: IntProperty()

    def execute(self, context: bpy.types.Context) -> set[str]:
        entry = preferences.addon_preferences(context)
        if entry is None or not 0 <= self.index < len(entry.extra_model_folders):
            return {"CANCELLED"}
        entry.extra_model_folders.remove(self.index)
        return {"FINISHED"}
