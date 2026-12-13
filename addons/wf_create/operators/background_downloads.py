import bpy

from .. import state


class WF_CREATE_OT_stop_downloads(bpy.types.Operator):
    bl_idname = "wf_create.stop_downloads"
    bl_label = "Stop"
    bl_description = "Pause the background model downloads; partial files are kept for later"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return state.background_running()

    def execute(self, context: bpy.types.Context) -> set[str]:
        state.stop_background()
        self.report({"INFO"}, "Background downloads paused")
        return {"FINISHED"}


class WF_CREATE_OT_resume_downloads(bpy.types.Operator):
    bl_idname = "wf_create.resume_downloads"
    bl_label = "Resume"
    bl_description = "Continue the background model downloads"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return (
            state.background is not None
            and state.job is not None
            and not state.background_running()
            and not state.job.snapshot().running
        )

    def execute(self, context: bpy.types.Context) -> set[str]:
        if not state.online():
            self.report(
                {"ERROR"},
                "Allow Online Access in Preferences > System > Network to download models.",
            )
            return {"CANCELLED"}
        if not state.background.start():
            self.report({"INFO"}, "Nothing left to download")
            return {"CANCELLED"}
        self.report({"INFO"}, "Background downloads resumed")
        return {"FINISHED"}
