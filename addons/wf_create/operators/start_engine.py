from pathlib import Path

import bpy

from .. import state
from ..core.engine_cli import EnginePaths
from ..core.install_plan import EngineStatus
from ..core.manifest import EngineManifest
from ..core.model_match import extra_model_paths_yaml
from ..runtime import installer
from ..runtime.fetch import Cancelled
from ..runtime.jobs import Report
from .detect_profile import apply_detection
from .job_modal import JobModal

_NOT_READY = {
    EngineStatus.NOT_INSTALLED: "The engine is not installed yet. Install it first.",
    EngineStatus.PARTIAL: "The engine install is not finished. Resume the install first.",
}


class WF_CREATE_OT_start_engine(bpy.types.Operator, JobModal):
    bl_idname = "wf_create.start_engine"
    bl_label = "Start Engine"
    bl_description = "Start the local AI engine on this computer"

    done_message = "Engine running"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return (
            state.session is not None
            and not state.session.running()
            and not state.job.snapshot().running
        )

    def execute(self, context: bpy.types.Context) -> set[str]:
        return {"FINISHED"} if self._start(context) else {"CANCELLED"}

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if not self._start(context):
            return {"CANCELLED"}
        return self.begin_modal(context)

    def _start(self, context: bpy.types.Context) -> bool:
        paths = state.engine_paths()
        try:
            dropped = installer.validate_reused(paths)
            status = state.engine_status_for(apply_detection(context))
            manifest = state.load_engine_manifest()
        except (ValueError, OSError) as error:
            self.report({"ERROR"}, str(error))
            return False
        if dropped:
            names = ", ".join(dropped)
            if status is not EngineStatus.INSTALLED:
                self.report(
                    {"ERROR"},
                    f"Model files you already had are gone or changed ({names}). "
                    "Run Resume Install to download them.",
                )
                return False
            self.report(
                {"INFO"},
                f"Model files you already had are gone or changed ({names}); "
                "they will be downloaded on the next install.",
            )
        if status is not EngineStatus.INSTALLED:
            self.report({"ERROR"}, _NOT_READY[status])
            return False

        state.bind_session()
        try:
            state.session.extra_models = _write_extra_models(paths, manifest)
        except OSError as error:
            self.report({"ERROR"}, f"Could not write the model folder list: {error}")
            return False

        session = state.session

        def work(report: Report, cancelled: Cancelled) -> None:
            report(0.0, "Starting the engine")
            session.start(cancelled)

        if not state.job.start(work):
            self.report({"ERROR"}, "Another engine task is already running.")
            return False
        return True


def _write_extra_models(paths: EnginePaths, manifest: EngineManifest) -> Path | None:
    reused = {key: Path(value) for key, value in installer.read_state(paths).reused.items()}
    text = extra_model_paths_yaml(reused, {model.id: model.target for model in manifest.models})
    if not text:
        paths.extra_paths_file.unlink(missing_ok=True)
        return None
    paths.extra_paths_file.write_text(text, encoding="utf-8")
    return paths.extra_paths_file
