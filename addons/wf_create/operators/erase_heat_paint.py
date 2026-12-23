import bpy

from ..selection import selected_source
from ..services.heat_stroke import erase_strokes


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
            return bool(selected_source(context).wf_create_retopology.paint_mark)
        except ValueError:
            return False

    def execute(self, context: bpy.types.Context) -> set[str]:
        erase_strokes(selected_source(context))
        return {"FINISHED"}
