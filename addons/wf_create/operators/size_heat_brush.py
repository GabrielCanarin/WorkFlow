import bpy

from ..core.heat import Brush
from ..on_screen import brush_in_hand


class WF_CREATE_OT_size_heat_brush(bpy.types.Operator):
    bl_idname = "wf_create.size_heat_brush"
    bl_label = "Brush Size"
    bl_description = "Move the mouse to change the size of the brush"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return brush_in_hand(context) is not Brush.NONE

    def invoke(self, _context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        path = "window_manager.wf_create.brush_size"
        bpy.ops.wm.radial_control("INVOKE_DEFAULT", data_path_primary=path)
        return {"FINISHED"}
