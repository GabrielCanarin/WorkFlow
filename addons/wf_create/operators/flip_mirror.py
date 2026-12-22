import bpy

from ..core.mirror import AXES
from .generate_retopology import selected_source


class WF_CREATE_OT_flip_mirror(bpy.types.Operator):
    bl_idname = "wf_create.flip_mirror"
    bl_label = "Keep the Other Side"
    bl_description = "Click to keep the other side. The tinted part is the one that is mirrored"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    axis: bpy.props.IntProperty(name="Axis", min=0, max=len(AXES) - 1)

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        try:
            selected_source(context)
        except ValueError:
            return False
        return True

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = selected_source(context).wf_create_retopology
        settings.mirror_below[self.axis] = not settings.mirror_below[self.axis]
        return {"FINISHED"}
