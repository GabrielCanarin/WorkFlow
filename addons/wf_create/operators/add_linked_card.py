import bpy
from bpy.props import BoolProperty, FloatProperty, StringProperty

from ..canvas.cards import ADDABLE_CARDS
from ..services.canvas_wiring import add_linked_card


class WF_CREATE_OT_add_linked_card(bpy.types.Operator):
    bl_idname = "wf_create.add_linked_card"
    bl_label = "Add Wired Card"
    bl_description = "Add this card where the wire was dropped, already wired"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    tree_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    node_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    socket_id: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    from_output: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})
    card: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    x: FloatProperty(options={"HIDDEN", "SKIP_SAVE"})
    y: FloatProperty(options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        tree = context.blend_data.node_groups.get(self.tree_name)
        node = tree.nodes.get(self.node_name) if tree is not None else None
        sockets = () if node is None else node.outputs if self.from_output else node.inputs
        start = next((item for item in sockets if item.identifier == self.socket_id), None)
        if start is None or self.card not in {card.bl_idname for card in ADDABLE_CARDS}:
            self.report({"ERROR"}, "The wire's card is gone; drag the wire again.")
            return {"CANCELLED"}
        scale = context.preferences.system.ui_scale or 1.0
        added = add_linked_card(tree, self.card, start, (self.x, self.y), scale)
        for other in tree.nodes:
            other.select = False
        added.select = True
        tree.nodes.active = added
        return {"FINISHED"}
