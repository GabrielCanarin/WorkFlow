import bpy

from ..core.heat import Brush
from ..on_screen import brush_in_hand

_DOES = {
    Brush.NONE: "Put the brush down",
    Brush.PAINT: "Drag over the model to ask for more quads there, with Shift for fewer. "
    "F changes the size, Esc puts it down",
    Brush.BLEND: "Drag over the model to make a place like what is around it. "
    "F changes the size, Esc puts it down",
}


class WF_CREATE_OT_pick_heat_brush(bpy.types.Operator):
    bl_idname = "wf_create.pick_heat_brush"
    bl_label = "Heat Map Brush"
    bl_options = {"INTERNAL"}

    brush: bpy.props.EnumProperty(
        name="Brush", items=[(brush.name, brush.value, _DOES[brush]) for brush in Brush]
    )

    @classmethod
    def description(
        cls, _context: bpy.types.Context, properties: bpy.types.OperatorProperties
    ) -> str:
        return _DOES[Brush[properties.brush]]

    def execute(self, context: bpy.types.Context) -> set[str]:
        # Picking the one in hand puts it down.
        settings = context.window_manager.wf_create
        settings.heat_brush = "NONE" if settings.heat_brush == self.brush else self.brush
        return {"FINISHED"}


class WF_CREATE_OT_drop_heat_brush(bpy.types.Operator):
    bl_idname = "wf_create.drop_heat_brush"
    bl_label = "Put the Brush Down"
    bl_description = "Go back to selecting"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return brush_in_hand(context) is not Brush.NONE

    def execute(self, context: bpy.types.Context) -> set[str]:
        context.window_manager.wf_create.heat_brush = Brush.NONE.name
        return {"FINISHED"}


class WF_CREATE_OT_size_heat_brush(bpy.types.Operator):
    bl_idname = "wf_create.size_heat_brush"
    bl_label = "Brush Size"
    bl_description = "Move the mouse to change the size of the brush"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return brush_in_hand(context) is not Brush.NONE

    def invoke(self, _context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        path = "window_manager.wf_create.brush_size"
        return bpy.ops.wm.radial_control("INVOKE_DEFAULT", data_path_primary=path)


classes = (
    WF_CREATE_OT_pick_heat_brush,
    WF_CREATE_OT_drop_heat_brush,
    WF_CREATE_OT_size_heat_brush,
)
