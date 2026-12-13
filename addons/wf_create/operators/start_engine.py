import bpy

from .. import completion, state
from ..core.profiles import Profile


class WF_CREATE_OT_start_engine(bpy.types.Operator):
    bl_idname = "wf_create.start_engine"
    bl_label = "Start Engine"
    bl_description = "Start the local AI engine on this computer"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return state.session is not None and not state.session.running() and not state.job_running()

    def execute(self, context: bpy.types.Context) -> set[str]:
        try:
            note = state.launch_engine(Profile(context.window_manager.wf_create.profile))
        except (RuntimeError, ValueError, OSError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        if note is not None:
            self.report({"INFO"}, note)
        completion.watch()
        return {"FINISHED"}
