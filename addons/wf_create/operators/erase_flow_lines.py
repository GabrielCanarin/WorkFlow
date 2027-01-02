import bpy

from .. import flow_pen, redraw
from ..selection import selected_source
from ..services.flow_lines import clear_lines
from ..services.heat_stroke import can_be_painted


class WF_CREATE_OT_erase_flow_lines(bpy.types.Operator):
    bl_idname = "wf_create.erase_flow_lines"
    bl_label = "Erase All"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    cuts: bpy.props.BoolProperty(
        name="Cuts",
        description="Remove the cuts instead of the lines",
        options={"SKIP_SAVE", "HIDDEN"},
    )

    @classmethod
    def description(
        cls, _context: bpy.types.Context, properties: bpy.types.OperatorProperties
    ) -> str:
        return f"Remove every {'cut' if properties.cuts else 'line'} drawn over this mesh"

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
        source = selected_source(context)
        if not any(line.cut is self.cuts for line in source.wf_create_retopology.lines):
            return {"CANCELLED"}
        clear_lines(source, cuts=self.cuts)
        # The click is on the sidebar, which would leave the view as it was.
        flow_pen.put_away()
        redraw.redraw_views()
        return {"FINISHED"}
