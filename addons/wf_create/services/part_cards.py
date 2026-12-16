# Puts the images of a generated part on its Part card: one card per Parts row, created and wired
# from the Parts card the first time, refreshed in place afterwards.
from collections.abc import Sequence
from pathlib import Path

import bpy

PART_CARD_ID = "WF_CreateNodePart"
_GAP = 60.0
_STACK_GAP = 40.0
# A card not drawn yet has no size; this is about the height of a Part card with its big preview.
_CARD_HEIGHT = 560.0


def show_part(
    tree: bpy.types.NodeTree, parts: bpy.types.Node, row: int, images: list[Path]
) -> bpy.types.Node:
    item = parts.items[row]
    card = part_card(tree, item.card)
    if card is None or _wired_elsewhere(card, parts):
        top = _next_slot(tree, parts)
        card = tree.nodes.new(PART_CARD_ID)
        card.location = (parts.location.x + parts.width + _GAP, top)
        item.card = card.uid
    if not card.inputs[0].links:
        tree.links.new(parts.outputs[0], card.inputs[0])
    card.part = item.name.strip()
    set_images(card, images)
    return card


def set_images(card: bpy.types.Node, images: Sequence[Path]) -> None:
    card.images.clear()
    for path in images:
        card.images.add().path = str(path)
    card.chosen = 0


def _next_slot(tree: bpy.types.NodeTree, parts: bpy.types.Node) -> float:
    # Part cards stack under each other to the right of their Parts card, with no holes.
    cards = [card for item in parts.items if (card := part_card(tree, item.card)) is not None]
    if not cards:
        return parts.location.y
    lowest = min(cards, key=lambda card: card.location.y - _height(card))
    return lowest.location.y - _height(lowest) - _STACK_GAP


def _height(card: bpy.types.Node) -> float:
    return card.dimensions.y or _CARD_HEIGHT


def add_image(card: bpy.types.Node, path: Path) -> None:
    card.images.add().path = str(path)
    card.chosen = len(card.images) - 1


def replace_image(card: bpy.types.Node, index: int, path: Path) -> None:
    if not 0 <= index < len(card.images):
        raise ValueError(f"The Part card has no variation {index + 1}.")
    card.images[index].path = str(path)


def part_card(tree: bpy.types.NodeTree, uid: str) -> bpy.types.Node | None:
    if not uid:
        return None
    return next(
        (node for node in tree.nodes if node.bl_idname == PART_CARD_ID and node.uid == uid), None
    )


def _wired_elsewhere(card: bpy.types.Node, parts: bpy.types.Node) -> bool:
    return any(link.from_node != parts for link in card.inputs[0].links)
