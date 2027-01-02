# A line drawn over the model with the mouse, for the edges of the quads to follow or to cut the
# model in parts. With Shift the mouse erases the lines it touches instead.
import bpy

from ..core.pen import FlowTool
from ..flow_knife import picked_tool
from ..flow_pen import put_away
from ..on_screen import flow_tool_in_hand


class WF_CREATE_OT_draw_flow_line(bpy.types.Operator):
    bl_idname = "wf_create.draw_flow_line"
    bl_label = "Draw Flow Line"
    bl_description = (
        "Draw a line for the edges to follow, or cut the model with the knife. Shift erases the "
        "one under the mouse"
    )
    bl_options = {"UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return flow_tool_in_hand(context) is not FlowTool.NONE

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        try:
            self._tool = picked_tool(context)
        except ValueError as reason:
            self.report({"WARNING"}, str(reason))
            return {"CANCELLED"}
        self._erasing, self._erased = event.shift, False
        mouse = event.mouse_region_x, event.mouse_region_y
        if self._erasing:
            self._erased = self._tool.erase(context, mouse)
        elif not self._tool.start(context, mouse):
            # Beside the mesh the click still selects.
            return {"PASS_THROUGH"}
        context.window_manager.modal_handler_add(self)
        context.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        mouse = event.mouse_region_x, event.mouse_region_y
        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            try:
                kept = self._erased if self._erasing else self._tool.finish(context, mouse)
            except ValueError as reason:
                self.report({"WARNING"}, str(reason))
                kept = False
            self._tool.aim(context, mouse, event.shift)
            context.area.tag_redraw()
            return {"FINISHED"} if kept else {"CANCELLED"}
        if event.type in {"ESC", "RIGHTMOUSE"} and not self._erased:
            self.cancel(context)
            return {"CANCELLED"}
        if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"}:
            if self._erasing:
                self._erased |= self._tool.erase(context, mouse)
            else:
                self._tool.draw(context, mouse)
            context.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def cancel(self, context: bpy.types.Context) -> None:
        put_away()
        context.area.tag_redraw()
