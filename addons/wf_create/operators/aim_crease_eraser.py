# Follows the mouse while the eraser is in hand, so that the view can show the crease under it.
import bpy

from .. import crease_eraser
from ..on_screen import eraser_in_hand


class WF_CREATE_OT_aim_crease_eraser(bpy.types.Operator):
    bl_idname = "wf_create.aim_crease_eraser"
    bl_label = "Aim Crease Eraser"
    bl_description = "Show the crease that a click would erase"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return eraser_in_hand(context)

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if crease_eraser.aim(context, (event.mouse_region_x, event.mouse_region_y)):
            context.area.tag_redraw()
        return {"PASS_THROUGH"}
