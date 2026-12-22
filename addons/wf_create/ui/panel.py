# The panel only reads values the add-on stored beforehand; nothing here touches the disk.
from enum import StrEnum

import bpy

from .. import properties, state
from ..core.install_plan import BYTES_PER_GB, EngineStatus
from ..core.requirements import DISK, Finding, Level, install_allowed
from ..operators.background_downloads import (
    WF_CREATE_OT_resume_downloads,
    WF_CREATE_OT_stop_downloads,
)
from ..operators.cancel_install import WF_CREATE_OT_cancel_install
from ..operators.install_engine import WF_CREATE_OT_install_engine
from ..operators.open_canvas import WF_CREATE_OT_open_canvas
from ..runtime.background import QueueState
from ..runtime.jobs import JobState


class Stage(StrEnum):
    CHECKING = "checking"
    NOT_INSTALLED = "not installed"
    INSTALLING = "installing"
    PAUSED = "paused"
    READY = "ready"
    UPDATE = "update"


class WF_CREATE_PT_engine(bpy.types.Panel):
    bl_label = "AI Engine"
    bl_idname = "WF_CREATE_PT_engine"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "WorkFlow"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False

        settings = context.window_manager.wf_create
        column = layout.column()
        column.scale_y = 1.6
        column.enabled = create_enabled(EngineStatus(settings.engine_status))
        column.operator(WF_CREATE_OT_open_canvas.bl_idname, icon="MESH_MONKEY")
        if state.job is None:
            return

        # A retopology has a panel of its own.
        job = state.job.snapshot() if state.retopology_job() is None else JobState()
        stage = stage_of(
            settings.detected,
            EngineStatus(settings.engine_status),
            settings.update_available,
            job.running,
        )
        findings = shown_findings(properties.stored_findings(settings), stage)
        if stage is not Stage.INSTALLING:
            self._draw_requirements(layout, settings, findings)
        if stage is Stage.INSTALLING:
            layout.label(text=progress_text(job))
            layout.progress(factor=job.progress, text="", type="BAR")
            layout.operator(WF_CREATE_OT_cancel_install.bl_idname, icon="CANCEL")
            return

        if job.error is not None:
            layout.label(text=job.error, icon="ERROR")
        layout.label(text=stage_text(stage), icon=stage_icon(stage))
        button = install_button_text(stage, settings.download_gb)
        if button is not None:
            row = layout.row()
            row.enabled = install_enabled(findings, settings.accept_below_minimum)
            row.operator(WF_CREATE_OT_install_engine.bl_idname, text=button, icon="IMPORT")
        if stage in (Stage.READY, Stage.UPDATE):
            self._draw_background(layout)

    def _draw_background(self, layout: bpy.types.UILayout) -> None:
        if state.background is None:
            return
        snapshot = state.background.snapshot()
        text = background_text(snapshot)
        if text is None:
            return
        row = layout.row()
        row.label(text=text, icon="IMPORT")
        if snapshot.running:
            row.operator(WF_CREATE_OT_stop_downloads.bl_idname, text="Pause", icon="PAUSE")
        else:
            row.operator(WF_CREATE_OT_resume_downloads.bl_idname, text="Resume", icon="PLAY")
        if snapshot.error is not None:
            layout.label(text=snapshot.error, icon="ERROR")

    def _draw_requirements(
        self,
        layout: bpy.types.UILayout,
        settings: bpy.types.PropertyGroup,
        findings: list[Finding],
    ) -> None:
        lines = problem_lines(findings)
        for text, level in lines:
            layout.label(text=text, icon=level_icon(level))
        if needs_acceptance(findings):
            layout.prop(settings, "accept_below_minimum")


def stage_of(detected: bool, status: EngineStatus, update: bool, job_running: bool) -> Stage:
    if job_running:
        return Stage.INSTALLING
    if not detected:
        return Stage.CHECKING
    if status is EngineStatus.NOT_INSTALLED:
        return Stage.NOT_INSTALLED
    if status is EngineStatus.PARTIAL:
        return Stage.PAUSED
    return Stage.UPDATE if update else Stage.READY


def create_enabled(status: EngineStatus) -> bool:
    return status is EngineStatus.INSTALLED


def stage_text(stage: Stage) -> str:
    return {
        Stage.CHECKING: "Checking your computer\N{HORIZONTAL ELLIPSIS}",
        Stage.NOT_INSTALLED: "Not installed",
        Stage.INSTALLING: "Installing",
        Stage.PAUSED: "Paused",
        Stage.READY: "Ready",
        Stage.UPDATE: "Engine update available",
    }[stage]


def stage_icon(stage: Stage) -> str:
    return {
        Stage.READY: "CHECKMARK",
        Stage.UPDATE: "INFO",
        Stage.PAUSED: "PAUSE",
    }.get(stage, "NONE")


def install_button_text(stage: Stage, download_gb: float) -> str | None:
    if stage is Stage.NOT_INSTALLED:
        return f"Install AI engine (about {download_gb:.0f} GB to download)"
    if stage is Stage.PAUSED:
        return "Resume"
    if stage is Stage.UPDATE:
        return "Update"
    return None


def progress_text(job: JobState) -> str:
    return f"{job.message} {job.progress:.0%}"


def shown_findings(findings: list[Finding], stage: Stage) -> list[Finding]:
    # The disk minimum is for a whole install. Once some of it is done less is needed, and the
    # installer measures what is left before it downloads anything.
    if stage in (Stage.CHECKING, Stage.NOT_INSTALLED):
        return findings
    return [finding for finding in findings if finding.item != DISK]


def problem_lines(findings: list[Finding]) -> list[tuple[str, Level]]:
    return [
        (_problem(finding), finding.level) for finding in findings if finding.level is not Level.OK
    ]


def _problem(finding: Finding) -> str:
    if finding.level is Level.BELOW_MINIMUM:
        return f"{finding.item}: {finding.found} (needs {finding.minimum})"
    return f"{finding.item}: {finding.found} (works better with {finding.recommended})"


def level_icon(level: Level) -> str:
    return {Level.OK: "CHECKMARK", Level.BELOW_RECOMMENDED: "INFO", Level.BELOW_MINIMUM: "ERROR"}[
        level
    ]


def needs_acceptance(findings: list[Finding]) -> bool:
    return any(finding.level is Level.BELOW_MINIMUM for finding in findings)


def install_enabled(findings: list[Finding], accepted: bool) -> bool:
    return bool(findings) and install_allowed(findings, accepted)


def background_text(snapshot: QueueState) -> str | None:
    left = snapshot.total_bytes - snapshot.done_bytes
    if left <= 0:
        return None

    gigabytes = left / BYTES_PER_GB
    if snapshot.running:
        return f"Downloading extra models in the background: {gigabytes:.1f} GB left"
    return f"Extra model downloads paused: {gigabytes:.1f} GB left"
