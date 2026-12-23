import bpy

from ..core.heat import Brush
from ..on_screen import brush_in_hand


class WF_CREATE_OT_drop_heat_brush(bpy.types.Operator):
    bl_idname = "wf_create.drop_heat_brush"
    bl_label = "Put the Brush Down"
    bl_description = "Go back to selecting"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return brush_in_hand(context) is not Brush.NONE

    def execute(self, context: bpy.types.Context) -> set[str]:
        context.window_manager.wf_create.heat_brush = Brush.NONE.name
        return {"FINISHED"}
