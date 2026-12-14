# Puts the images of a generated part on its Part card: one card per Parts row, created and wired
# from the Parts card the first time, refreshed in place afterwards.
from pathlib import Path

import bpy

PART_CARD_ID = "WF_CreateNodePart"
_GAP = 60.0
_ROW_SPACING = 420.0


def show_part(
    tree: bpy.types.NodeTree, parts: bpy.types.Node, row: int, images: list[Path]
) -> bpy.types.Node:
    item = parts.items[row]
    card = part_card(tree, item.card)
    if card is None:
        card = tree.nodes.new(PART_CARD_ID)
        card.location = (
            parts.location.x + parts.width + _GAP,
            parts.location.y - row * _ROW_SPACING,
        )
        item.card = card.name
    if not any(link.from_node == parts for link in card.inputs[0].links):
        tree.links.new(parts.outputs[0], card.inputs[0])
    card.part = item.name.strip()
    card.images.clear()
    for path in images:
        card.images.add().path = str(path)
    card.chosen = 0
    return card


def replace_image(card: bpy.types.Node, index: int, path: Path) -> None:
    if not 0 <= index < len(card.images):
        raise ValueError(f"The Part card has no variation {index + 1}.")
    card.images[index].path = str(path)


def part_card(tree: bpy.types.NodeTree, name: str) -> bpy.types.Node | None:
    node = tree.nodes.get(name) if name else None
    return node if node is not None and node.bl_idname == PART_CARD_ID else None
