import bpy

from .. import flow_pen, redraw
from ..selection import selected_source
from ..services.flow_lines import clear_lines
from ..services.heat_stroke import can_be_painted


class WF_CREATE_OT_erase_flow_lines(bpy.types.Operator):
    bl_idname = "wf_create.erase_flow_lines"
    bl_label = "Erase Lines"
    bl_description = "Remove every line and cut drawn over this mesh"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if context.mode != "OBJECT":
            return False
        try:
            source = selected_source(context)
        except ValueError:
            return False
        return bool(source.wf_create_retopology.lines) and can_be_painted(source)

    def execute(self, context: bpy.types.Context) -> set[str]:
        clear_lines(selected_source(context))
        # The click is on the sidebar, which would leave the view as it was.
        flow_pen.put_away()
        redraw.redraw_views()
        return {"FINISHED"}
