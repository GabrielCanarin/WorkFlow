import bpy

from .. import preferences, state
from ..core.engine_cli import extra_model_paths_yaml
from ..runtime.fetch import Cancelled
from ..runtime.jobs import Report
from .job_modal import JobModal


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
        if not state.engine_installed():
            self.report({"ERROR"}, "The engine is not installed yet. Install it first.")
            return False

        paths = state.engine_paths()
        folder = preferences.extra_models_folder(context)
        try:
            if folder is not None:
                paths.extra_paths_file.write_text(extra_model_paths_yaml(folder), encoding="utf-8")
        except OSError as error:
            self.report({"ERROR"}, f"Could not write the model folder list: {error}")
            return False
        state.extra_models = paths.extra_paths_file if folder is not None else None

        session = state.session

        def work(report: Report, cancelled: Cancelled) -> None:
            report(0.0, "Starting the engine")
            session.start(cancelled)

        if not state.job.start(work):
            self.report({"ERROR"}, "Another engine task is already running.")
            return False
        return True
