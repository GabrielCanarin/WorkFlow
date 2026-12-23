# Follows the mouse while a brush of the heat map is in hand, so that the view can show what the
# brush would paint before the button is pressed.
import bpy

from ..core.heat import Brush
from ..heat_brush import Hand, put_away
from ..on_screen import brush_in_hand


class WF_CREATE_OT_aim_heat_brush(bpy.types.Operator):
    bl_idname = "wf_create.aim_heat_brush"
    bl_label = "Aim Heat Map Brush"
    bl_description = "Show what the brush would paint"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return brush_in_hand(context) is not Brush.NONE

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        try:
            place = event.mouse_region_x, event.mouse_region_y
            Hand(context).aim(context, place, event.shift)
        except ValueError:
            put_away()
        context.area.tag_redraw()
        return {"PASS_THROUGH"}
