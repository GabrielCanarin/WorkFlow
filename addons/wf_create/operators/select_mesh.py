import bpy
from bpy.props import StringProperty

from ..canvas.cards import WF_CreateNodeMesh, card_mesh, low_poly
from ..canvas.tree import find_card
from ..services.retopology import own_result


def _card_meshes(
    card: bpy.types.Node | None,
) -> tuple[bpy.types.Object | None, bpy.types.Object | None]:
    # The mesh of the card, and the one in the same place that would cover it.
    if card is None:
        return None, None
    if isinstance(card, WF_CreateNodeMesh):
        high = card.last_mesh
        return high, own_result(high) if high is not None else None
    high, low = card_mesh(card), low_poly(card)
    return (high, None) if low is None else (low, high)


def _frame(context: bpy.types.Context) -> None:
    # Frames the selection in every open 3D View, as View Selected would there.
    for area in context.screen.areas if context.screen else ():
        if area.type != "VIEW_3D":
            continue
        region = next((region for region in area.regions if region.type == "WINDOW"), None)
        if region is not None:
            with context.temp_override(area=area, region=region):
                bpy.ops.view3d.view_selected()


class WF_CREATE_OT_select_mesh(bpy.types.Operator):
    bl_idname = "wf_create.select_mesh"
    bl_label = "Select Mesh"
    bl_description = "Select this card's mesh and frame it in the 3D View"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    tree_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    node_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        card = find_card(context.blend_data, self.tree_name, self.node_name, bpy.types.Node)
        obj, covering = _card_meshes(card)
        in_layer = context.view_layer.objects
        if obj is None or obj.name not in in_layer:
            self.report({"ERROR"}, "Generate a mesh on the 3D card first.")
            return {"CANCELLED"}
        obj.hide_set(False)
        if covering is not None and covering.name in in_layer:
            covering.hide_set(True)
        for other in in_layer:
            other.select_set(other == obj)
        in_layer.active = obj
        _frame(context)
        return {"FINISHED"}
