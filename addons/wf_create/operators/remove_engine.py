import bpy

from .. import detection, state
from ..runtime.install_state import read_state
from ..runtime.removal import remove_engine, summary


class WF_CREATE_OT_remove_engine(bpy.types.Operator):
    bl_idname = "wf_create.remove_engine"
    bl_label = "Remove Engine"
    bl_description = (
        "Delete the engine, its custom nodes and the model files this extension downloaded. "
        "Models found elsewhere on this computer, custom nodes you added and your own files "
        "are kept"
    )

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return state.job is not None and not state.job.snapshot().running

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context: bpy.types.Context) -> set[str]:
        paths = state.engine_paths()
        # Nothing may write into the folder or hold a model open while it is deleted.
        state.stop_background()
        if state.background_alive():
            self.report({"ERROR"}, "Still stopping downloads, try again in a moment.")
            return {"CANCELLED"}
        if state.session is not None:
            state.session.stop()
        state.background = None

        try:
            manifest = state.load_engine_manifest()
            targets = [model.target for model in manifest.models]
            nodes = [node.id for node in manifest.nodes]
            report = remove_engine(paths, read_state(paths), targets, nodes)
        except (OSError, ValueError) as error:
            self.report({"ERROR"}, f"Could not remove the engine: {error}")
            return {"CANCELLED"}

        detection.refresh_engine(context)
        self.report({"INFO"}, summary(report))
        return {"FINISHED"}
