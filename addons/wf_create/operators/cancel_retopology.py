import bpy

from .. import state


class WF_CREATE_OT_cancel_retopology(bpy.types.Operator):
    bl_idname = "wf_create.cancel_retopology"
    bl_label = "Cancel"
    bl_description = "Stop the retopology; the scene stays as it is"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        job = state.retopology_job()
        return job is not None and job.running

    def execute(self, context: bpy.types.Context) -> set[str]:
        state.job.cancel()
        self.report({"INFO"}, "Cancelling the retopology")
        return {"FINISHED"}
