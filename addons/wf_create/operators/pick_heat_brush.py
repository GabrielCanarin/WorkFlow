import bpy

from ..core.heat import Brush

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
