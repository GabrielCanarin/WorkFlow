import bpy

from .. import state


class WF_CREATE_OT_cancel_install(bpy.types.Operator):
    bl_idname = "wf_create.cancel_install"
    bl_label = "Cancel"
    bl_description = "Stop the running engine task; finished steps are kept for the next try"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return state.job is not None and state.job.snapshot().running

    def execute(self, context: bpy.types.Context) -> set[str]:
        state.job.cancel()
        return {"FINISHED"}
