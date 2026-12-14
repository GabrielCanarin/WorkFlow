# Shift+A on the Create 3D canvas: the cards the user can add by hand.
import bpy

from ..canvas.cards import (
    TREE_ID,
    WF_CreateNodeImage,
    WF_CreateNodeMesh,
    WF_CreateNodeParts,
    WF_CreateNodeTexture,
)

CARDS = (WF_CreateNodeImage, WF_CreateNodeParts, WF_CreateNodeMesh, WF_CreateNodeTexture)


def draw_cards(menu: bpy.types.Menu, context: bpy.types.Context) -> None:
    space = context.space_data
    if getattr(space, "tree_type", None) != TREE_ID:
        return
    layout = menu.layout
    for card in CARDS:
        properties = layout.operator("node.add_node", text=card.bl_label, icon=card.bl_icon)
        properties.type = card.bl_idname
        properties.use_transform = True


def register() -> None:
    bpy.types.NODE_MT_add.append(draw_cards)


def unregister() -> None:
    bpy.types.NODE_MT_add.remove(draw_cards)
