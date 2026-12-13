import bpy
from bpy.props import IntProperty, StringProperty

from ..canvas.cards import PICK_VERSION_ID, WF_CreateNodeMesh
from ..canvas.tree import find_card
from ..services.importer import show_version


class WF_CREATE_OT_pick_version(bpy.types.Operator):
    bl_idname = PICK_VERSION_ID
    bl_label = "Pick Version"
    bl_description = "Show this version in the scene and hide the other versions of the card"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    node_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    version: IntProperty(name="Version", description="Version to show", default=1, min=1)

    def execute(self, context: bpy.types.Context) -> set[str]:
        card = find_card(context.blend_data, self.tree_name, self.node_name, WF_CreateNodeMesh)
        if card is None:
            self.report({"ERROR"}, "Pick a 3D card on the Create 3D canvas first.")
            return {"CANCELLED"}
        try:
            show_version(card, self.version)
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Showing version {self.version}")
        return {"FINISHED"}
