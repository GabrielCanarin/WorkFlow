import bpy

from .. import state


class WF_CREATE_OT_stop_engine(bpy.types.Operator):
    bl_idname = "wf_create.stop_engine"
    bl_label = "Stop Engine"
    bl_description = "Stop the local AI engine and free its memory"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return state.session is not None and state.session.running()

    def execute(self, context: bpy.types.Context) -> set[str]:
        state.session.stop()
        self.report({"INFO"}, "Engine stopped")
        return {"FINISHED"}
