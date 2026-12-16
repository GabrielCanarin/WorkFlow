import bpy
from bpy.props import BoolProperty, FloatProperty, StringProperty

from ..canvas.cards import ADDABLE_CARDS
from ..services.canvas_wiring import add_linked_card, find_socket, ui_scale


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
        start = find_socket(
            context.blend_data, self.tree_name, self.node_name, self.socket_id, self.from_output
        )
        if start is None or self.card not in {card.bl_idname for card in ADDABLE_CARDS}:
            self.report({"ERROR"}, "The wire's card is gone; drag the wire again.")
            return {"CANCELLED"}
        tree = start.id_data
        added = add_linked_card(self.card, start, (self.x, self.y), ui_scale(context.preferences))
        for other in tree.nodes:
            other.select = False
        added.select = True
        tree.nodes.active = added
        return {"FINISHED"}
