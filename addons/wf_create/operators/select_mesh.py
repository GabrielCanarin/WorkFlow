import bpy
from bpy.props import StringProperty

from ..canvas.cards import WF_CreateNodeMesh, card_mesh, low_polys
from ..canvas.tree import find_card
from ..services.retopology import own_results


def _card_meshes(
    card: bpy.types.Node | None,
) -> tuple[list[bpy.types.Object], list[bpy.types.Object]]:
    # The meshes of the card, and the ones in the same place that would cover them.
    if card is None:
        return [], []
    of_shape = isinstance(card, WF_CreateNodeMesh)
    high = card.last_mesh if of_shape else card_mesh(card)
    if high is None:
        return [], []
    lows = own_results(high) if of_shape else low_polys(card)
    return ([high], lows) if of_shape or not lows else (lows, [high])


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
        in_layer = context.view_layer.objects
        wanted, covering = (
            [obj for obj in meshes if obj.name in in_layer] for meshes in _card_meshes(card)
        )
        if not wanted:
            self.report({"ERROR"}, "Generate a mesh on the 3D card first.")
            return {"CANCELLED"}
        for obj in covering:
            obj.hide_set(True)
        for obj in wanted:
            obj.hide_set(False)
        for obj in in_layer:
            obj.select_set(obj in wanted)
        in_layer.active = wanted[0]
        _frame(context)
        return {"FINISHED"}
