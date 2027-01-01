import bpy

from ..core.pen import FlowTool

_DOES = {
    FlowTool.NONE: "Put the tool down",
    FlowTool.DRAW: "Drag over the model to show which way the edges run. Shift erases the line "
    "under the mouse, Esc puts the pen down",
    FlowTool.CUT: "Drag across the model to cut it in two, or around a place to cut that place "
    "out. Each part becomes a mesh of its own. Shift erases the cut under the mouse, Esc puts the "
    "knife down",
}


class WF_CREATE_OT_pick_flow_tool(bpy.types.Operator):
    bl_idname = "wf_create.pick_flow_tool"
    bl_label = "Flow Tool"
    bl_options = {"INTERNAL"}

    tool: bpy.props.EnumProperty(
        name="Tool", items=[(tool.name, tool.value, _DOES[tool]) for tool in FlowTool]
    )

    @classmethod
    def description(
        cls, _context: bpy.types.Context, properties: bpy.types.OperatorProperties
    ) -> str:
        return _DOES[FlowTool[properties.tool]]

    def execute(self, context: bpy.types.Context) -> set[str]:
        # Picking the one in hand puts it down.
        settings = context.window_manager.wf_create
        settings.flow_tool = "NONE" if settings.flow_tool == self.tool else self.tool
        return {"FINISHED"}
