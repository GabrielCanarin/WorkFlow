import bpy
from bpy.props import StringProperty

from .. import state
from ..canvas.cards import CANCEL_ID, WF_CreateNodeMesh
from ..canvas.tree import find_card


class WF_CREATE_OT_cancel_generation(bpy.types.Operator):
    bl_idname = CANCEL_ID
    bl_label = "Cancel"
    bl_description = "Stop the running generation; nothing is imported"

    tree_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    node_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return state.job_running()

    def execute(self, context: bpy.types.Context) -> set[str]:
        card = find_card(context.blend_data, self.tree_name, self.node_name, WF_CreateNodeMesh)
        if card is None or not state.generation_running(card.run_token):
            self.report({"ERROR"}, "No generation is running on this card.")
            return {"CANCELLED"}
        state.job.cancel()
        self.report({"INFO"}, "Cancelling the generation")
        return {"FINISHED"}
