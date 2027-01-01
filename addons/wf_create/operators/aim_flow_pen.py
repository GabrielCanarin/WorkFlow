# Follows the mouse while the pen or the knife is in hand, so that the view can show it and, with
# Shift, the line that a click would erase.
import bpy

from ..core.pen import FlowTool
from ..flow_knife import tool_in_hand
from ..flow_pen import put_away
from ..on_screen import flow_tool_in_hand


class WF_CREATE_OT_aim_flow_pen(bpy.types.Operator):
    bl_idname = "wf_create.aim_flow_pen"
    bl_label = "Aim Flow Pen"
    bl_description = "Show the pen and the line it would erase"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return flow_tool_in_hand(context) is not FlowTool.NONE

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        try:
            mouse = event.mouse_region_x, event.mouse_region_y
            tool_in_hand(context).aim(context, mouse, event.shift)
        except ValueError:
            put_away()
        context.area.tag_redraw()
        return {"PASS_THROUGH"}
