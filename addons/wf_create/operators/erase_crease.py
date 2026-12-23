# A click on a crease for the quads not to follow it, and once more to bring it back.
import bpy

from .. import crease_eraser
from ..on_screen import eraser_in_hand


class WF_CREATE_OT_erase_crease(bpy.types.Operator):
    bl_idname = "wf_create.erase_crease"
    bl_label = "Erase Crease"
    bl_description = "The quads no longer follow the crease under the mouse, or do so again"
    bl_options = {"UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return eraser_in_hand(context)

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        try:
            erased = crease_eraser.click(context, (event.mouse_region_x, event.mouse_region_y))
        except ValueError as reason:
            self.report({"WARNING"}, str(reason))
            return {"CANCELLED"}
        context.area.tag_redraw()
        # Beside a line the click still selects.
        return {"FINISHED"} if erased else {"PASS_THROUGH"}
