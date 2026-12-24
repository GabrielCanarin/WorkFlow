import bpy

from ..canvas.tree import open_tree


class WF_CREATE_OT_delete_cards(bpy.types.Operator):
    bl_idname = "wf_create.delete_cards"
    bl_label = "Delete Cards"
    bl_description = "Delete the selected cards and wire the ones before them to the ones after"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return open_tree(context) is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        return bpy.ops.node.delete_reconnect()
