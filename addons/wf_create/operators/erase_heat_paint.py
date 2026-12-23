import bpy

from .. import redraw
from ..selection import selected_source
from ..services.heat_stroke import can_be_painted, erase_strokes, is_painted


class WF_CREATE_OT_erase_heat_paint(bpy.types.Operator):
    bl_idname = "wf_create.erase_heat_paint"
    bl_label = "Erase Paint"
    bl_description = "Remove everything painted and go back to the automatic map"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if context.mode != "OBJECT":
            return False
        try:
            source = selected_source(context)
        except ValueError:
            return False
        return can_be_painted(source) and is_painted(source)

    def execute(self, context: bpy.types.Context) -> set[str]:
        erase_strokes(selected_source(context))
        # The click is on the sidebar, which would leave the view as it was.
        redraw.redraw_views()
        return {"FINISHED"}
