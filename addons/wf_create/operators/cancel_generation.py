import bpy

from .. import state
from ..canvas.cards import CANCEL_ID


class WF_CREATE_OT_cancel_generation(bpy.types.Operator):
    bl_idname = CANCEL_ID
    bl_label = "Cancel"
    bl_description = "Stop the running generation; nothing is imported"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return state.job_running()

    def execute(self, context: bpy.types.Context) -> set[str]:
        state.job.cancel()
        self.report({"INFO"}, "Cancelling the generation")
        return {"FINISHED"}
