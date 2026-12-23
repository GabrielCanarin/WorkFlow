# A stroke over the heat map, from the press of the mouse to its release. It only shows on the
# screen until then, so a large mesh is saved once.
import bpy

from .. import heat_reader
from ..core.heat import Brush, places_between
from ..heat_brush import Hand
from ..on_screen import brush_in_hand

# How far apart the brush touches, in radii.
_SPACING = 0.25


class WF_CREATE_OT_paint_heat(bpy.types.Operator):
    bl_idname = "wf_create.paint_heat"
    bl_label = "Paint Heat Map"
    bl_description = "Paint where the quads are small. Shift paints where they are large"
    bl_options = {"UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return brush_in_hand(context) is not Brush.NONE

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        try:
            self._hand = Hand(context)
        except ValueError as reason:
            self.report({"WARNING"}, str(reason))
            return {"CANCELLED"}
        self._last = event.mouse_region_x, event.mouse_region_y
        self._move(context, event, [self._last])
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            return self._finish(context, event)
        if event.type in {"ESC", "RIGHTMOUSE"}:
            self.cancel(context)
            return {"CANCELLED"}
        if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE", "LEFT_SHIFT", "RIGHT_SHIFT"}:
            mouse = event.mouse_region_x, event.mouse_region_y
            spacing = max(1, _SPACING * context.window_manager.wf_create.brush_size)
            self._move(context, event, places_between(self._last, mouse, spacing))
        return {"RUNNING_MODAL"}

    def cancel(self, context: bpy.types.Context) -> None:
        heat_reader.end_stroke()
        context.area.tag_redraw()

    def _finish(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        mouse = event.mouse_region_x, event.mouse_region_y
        try:
            kept = self._hand.keep(context)
            self._hand.aim(context, mouse, event.shift)
        finally:
            self.cancel(context)
        return {"FINISHED"} if kept else {"CANCELLED"}

    def _move(
        self, context: bpy.types.Context, event: bpy.types.Event, places: list[tuple[float, float]]
    ) -> None:
        if places:
            self._hand.paint(context, places, event.shift, event.pressure)
            self._last = places[-1]
        mouse = event.mouse_region_x, event.mouse_region_y
        self._hand.aim(context, mouse, event.shift, painting=True)
        context.area.tag_redraw()
