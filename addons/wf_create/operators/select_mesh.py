import bpy
from bpy.props import StringProperty

from ..canvas.cards import WF_CreateNodeMesh, WF_CreateNodeTexture, card_mesh
from ..canvas.tree import find_card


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
        data = context.blend_data
        texture = find_card(data, self.tree_name, self.node_name, WF_CreateNodeTexture)
        mesh_card = find_card(data, self.tree_name, self.node_name, WF_CreateNodeMesh)
        obj = mesh_card.last_mesh if mesh_card is not None else None
        if texture is not None:
            obj = card_mesh(texture)
        if obj is None or obj.name not in context.view_layer.objects:
            self.report({"ERROR"}, "Generate a mesh on the 3D card first.")
            return {"CANCELLED"}
        for other in context.view_layer.objects:
            other.select_set(other == obj)
        context.view_layer.objects.active = obj
        _frame(context)
        return {"FINISHED"}
