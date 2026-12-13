import bpy

from .. import preferences, properties, state
from ..core.install_plan import EngineStatus
from ..core.profiles import Profile
from ..core.requirements import Finding, Level, install_allowed
from ..operators.background_downloads import (
    WF_CREATE_OT_resume_downloads,
    WF_CREATE_OT_stop_downloads,
)
from ..operators.cancel_install import WF_CREATE_OT_cancel_install
from ..operators.check_machine import WF_CREATE_OT_check_machine
from ..operators.install_engine import WF_CREATE_OT_install_engine
from ..operators.remove_engine import WF_CREATE_OT_remove_engine
from ..operators.start_engine import WF_CREATE_OT_start_engine
from ..operators.stop_engine import WF_CREATE_OT_stop_engine
from ..runtime.background import QueueState

_BYTES_PER_GB = 1024**3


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

        settings = context.window_manager.wf_create
        self._draw_machine(layout, settings)
        self._draw_background(layout)
        if not settings.detected or state.job is None or state.session is None:
            return

        snapshot = state.job.snapshot()
        if snapshot.running:
            layout.progress(factor=snapshot.progress, text=snapshot.message, type="BAR")
            layout.operator(WF_CREATE_OT_cancel_install.bl_idname, icon="CANCEL")
            return
        if snapshot.error is not None:
            layout.label(text=snapshot.error, icon="ERROR")

        layout.separator()
        status = _status(Profile(settings.profile))
        running = state.session.running()
        layout.label(text=f"Engine: {'running' if running else status.value}")
        if running:
            layout.operator(WF_CREATE_OT_stop_engine.bl_idname, icon="PAUSE")
        elif status is EngineStatus.INSTALLED:
            layout.operator(WF_CREATE_OT_start_engine.bl_idname, icon="PLAY")
        update = state.engine_update_available()
        if update and status is EngineStatus.INSTALLED:
            layout.label(text="Engine update available", icon="INFO")
        text = install_button_text(status, update)
        if text is not None and not running:
            row = layout.row()
            row.enabled = install_enabled(
                properties.stored_findings(settings), settings.accept_below_minimum
            )
            row.operator(WF_CREATE_OT_install_engine.bl_idname, text=text, icon="IMPORT")
        if status is not EngineStatus.NOT_INSTALLED and not running:
            layout.operator(WF_CREATE_OT_remove_engine.bl_idname, icon="TRASH")

    def _draw_background(self, layout: bpy.types.UILayout) -> None:
        if state.background is None:
            return
        snapshot = state.background.snapshot()
        text = background_text(snapshot)
        if text is None:
            return
        box = layout.box()
        box.label(text=text, icon="IMPORT")
        if snapshot.error is not None:
            box.label(text=snapshot.error, icon="ERROR")
        if snapshot.running:
            box.operator(WF_CREATE_OT_stop_downloads.bl_idname, icon="PAUSE")
        else:
            box.operator(WF_CREATE_OT_resume_downloads.bl_idname, icon="PLAY")

    def _draw_requirements(
        self, layout: bpy.types.UILayout, settings: bpy.types.PropertyGroup
    ) -> None:
        findings = properties.stored_findings(settings)
        box = layout.box()
        box.label(text="Requirements")
        for finding in findings:
            hint = "" if finding.level is Level.OK else f" (needs {finding.minimum})"
            box.label(
                text=f"{finding.item}: {finding.found}{hint}",
                icon=level_icon(finding.level),
            )
        if needs_acceptance(findings):
            box.prop(settings, "accept_below_minimum")
        box.operator(WF_CREATE_OT_check_machine.bl_idname, text="Check Again", icon="FILE_REFRESH")

    def _draw_folder(self, layout: bpy.types.UILayout, settings: bpy.types.PropertyGroup) -> None:
        box = layout.box()
        entry = preferences.addon_preferences(bpy.context)
        if entry is not None:
            box.prop(entry, "engine_folder")
        for drive in settings.drives:
            box.label(text=f"{drive.path}: {drive.free_gb:.0f} GB free", icon="DISK_DRIVE")

    def _draw_machine(self, layout: bpy.types.UILayout, settings: bpy.types.PropertyGroup) -> None:
        if not settings.detected:
            layout.operator(WF_CREATE_OT_check_machine.bl_idname, icon="FILE_REFRESH")
            return
        self._draw_requirements(layout, settings)
        self._draw_folder(layout, settings)
        layout.label(text=f"Profile: {settings.profile.capitalize()}", icon="PREFERENCES")
        layout.label(text=settings.profile_reason)
        layout.label(text=f"Disk space needed: about {settings.disk_needed_gb:.0f} GB")
        if not settings.gpu_found:
            layout.label(text="No NVIDIA GPU found: untested GPU", icon="ERROR")


def level_icon(level: Level) -> str:
    return {Level.OK: "CHECKMARK", Level.BELOW_RECOMMENDED: "INFO", Level.BELOW_MINIMUM: "ERROR"}[
        level
    ]


def needs_acceptance(findings: list[Finding]) -> bool:
    return any(finding.level is Level.BELOW_MINIMUM for finding in findings)


def install_enabled(findings: list[Finding], accepted: bool) -> bool:
    return bool(findings) and install_allowed(findings, accepted)


def install_button_text(status: EngineStatus, update: bool = False) -> str | None:
    if status is EngineStatus.INSTALLED:
        return "Update Engine" if update else None
    if status is EngineStatus.PARTIAL:
        return "Engine update available \N{EM DASH} Resume Install" if update else "Resume Install"
    return "Install Engine"


def _status(profile: Profile) -> EngineStatus:
    try:
        return state.engine_status_for(profile)
    except (ValueError, OSError):
        return EngineStatus.NOT_INSTALLED


def background_text(snapshot: QueueState) -> str | None:
    left = snapshot.total_bytes - snapshot.done_bytes
    if left <= 0:
        return None

    gigabytes = left / _BYTES_PER_GB
    if snapshot.running:
        return f"Downloading in the background: {gigabytes:.1f} GB left"
    return f"Background downloads paused: {gigabytes:.1f} GB left"
