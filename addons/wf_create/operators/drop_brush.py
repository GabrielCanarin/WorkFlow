import bpy

from ..core.heat import Brush
from ..core.pen import FlowTool
from ..on_screen import brush_in_hand, flow_tool_in_hand


class WF_CREATE_OT_drop_brush(bpy.types.Operator):
    bl_idname = "wf_create.drop_brush"
    bl_label = "Put the Brush Down"
    bl_description = "Go back to selecting"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return (
            brush_in_hand(context) is not Brush.NONE
            or flow_tool_in_hand(context) is not FlowTool.NONE
        )

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.window_manager.wf_create
        if flow_tool_in_hand(context) is not FlowTool.NONE:
            settings.flow_tool = FlowTool.NONE.name
        else:
            settings.heat_brush = Brush.NONE.name
        return {"FINISHED"}
