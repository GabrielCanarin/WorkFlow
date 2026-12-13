import bpy

from .. import state
from ..operators.cancel_install import WF_CREATE_OT_cancel_install
from ..operators.detect_profile import WF_CREATE_OT_detect_profile
from ..operators.install_engine import WF_CREATE_OT_install_engine
from ..operators.start_engine import WF_CREATE_OT_start_engine
from ..operators.stop_engine import WF_CREATE_OT_stop_engine


class WF_CREATE_PT_engine(bpy.types.Panel):
    bl_label = "Create 3D Engine"
    bl_idname = "WF_CREATE_PT_engine"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "WorkFlow"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False

        settings = context.scene.wf_create
        self._draw_machine(layout, settings)
        if state.job is None or state.session is None:
            return

        snapshot = state.job.snapshot()
        if snapshot.running:
            layout.progress(factor=snapshot.progress, text=snapshot.message, type="BAR")
            layout.operator(WF_CREATE_OT_cancel_install.bl_idname, icon="CANCEL")
            return
        if snapshot.error is not None:
            layout.label(text=snapshot.error, icon="ERROR")

        layout.separator()
        layout.label(text=f"Engine: {_engine_status(state.session.running())}")
        if state.session.running():
            layout.operator(WF_CREATE_OT_stop_engine.bl_idname, icon="PAUSE")
        else:
            layout.operator(WF_CREATE_OT_start_engine.bl_idname, icon="PLAY")
        if not state.engine_installed():
            layout.operator(WF_CREATE_OT_install_engine.bl_idname, icon="IMPORT")

    def _draw_machine(self, layout: bpy.types.UILayout, settings: bpy.types.PropertyGroup) -> None:
        if not settings.detected:
            layout.operator(WF_CREATE_OT_detect_profile.bl_idname, icon="FILE_REFRESH")
            return
        layout.label(text=f"Profile: {settings.profile.capitalize()}", icon="PREFERENCES")
        layout.label(text=settings.profile_reason)
        layout.label(text=f"Disk space needed: about {settings.disk_needed_gb:.0f} GB")
        if not settings.gpu_found:
            layout.label(text="No NVIDIA GPU found: untested GPU", icon="ERROR")


def _engine_status(running: bool) -> str:
    if running:
        return "running"
    return "installed" if state.engine_installed() else "not installed"
