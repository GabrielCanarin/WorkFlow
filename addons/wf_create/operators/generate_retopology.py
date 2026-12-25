# Generate Retopology on the panel: turn the one selected mesh into quads.
import functools

import bpy

from .. import completion, state
from ..selection import selected_source
from .quads import finish_quads, start_quads


class WF_CREATE_OT_generate_retopology(bpy.types.Operator):
    bl_idname = "wf_create.generate_retopology"
    bl_label = "Generate Retopology"
    bl_description = (
        "Make a clean mesh of quads over the selected one, which is only hidden. "
        "Generating again replaces the last result"
    )

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if context.mode != "OBJECT":
            cls.poll_message_set("Go back to Object Mode first")
            return False
        return state.job is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        try:
            source = selected_source(context)
            if state.job_running():
                raise RuntimeError("Another task is already running.")
            pending = start_quads(source, context.evaluated_depsgraph_get())
        except (RuntimeError, ValueError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        completion.watch(functools.partial(finish_quads, pending))
        self.report({"INFO"}, f"Generating the retopology of {source.name}")
        return {"FINISHED"}
