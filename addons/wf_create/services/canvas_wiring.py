# Turns the canvas cards into boxes for core/wiring and makes the wires a drag asks for: to a card
# under the mouse, or to a new card added where the wire was dropped.
from dataclasses import dataclass

import bpy

from ..canvas.cards import ADDABLE_CARDS, CanvasCard
from ..core.wiring import Box, Point, SocketHit, matching_socket, new_card_location


@dataclass(frozen=True)
class Canvas:
    nodes: list[bpy.types.Node]
    boxes: list[Box]


def _shown(sockets: bpy.types.NodeOutputs | bpy.types.NodeInputs) -> list[bpy.types.NodeSocket]:
    return [socket for socket in sockets if socket.enabled and not socket.hide]


def read_canvas(tree: bpy.types.NodeTree, scale: float) -> Canvas:
    # Collapsed cards draw their sockets elsewhere; Blender's own drag handles them.
    nodes = [node for node in tree.nodes if isinstance(node, CanvasCard) and not node.hide]
    boxes = []
    for node in nodes:
        x, y = node.location_absolute
        width, height = node.dimensions
        boxes.append(
            Box(
                left=x * scale,
                bottom=y * scale - height,
                right=x * scale + width,
                top=y * scale,
                outputs=tuple(socket.bl_idname for socket in _shown(node.outputs)),
                inputs=tuple(socket.bl_idname for socket in _shown(node.inputs)),
            )
        )
    return Canvas(nodes, boxes)


def hit_socket(canvas: Canvas, hit: SocketHit) -> bpy.types.NodeSocket:
    node = canvas.nodes[hit.card]
    return _shown(node.outputs if hit.is_output else node.inputs)[hit.index]


def connect(
    tree: bpy.types.NodeTree, output: bpy.types.NodeSocket, input_: bpy.types.NodeSocket
) -> bpy.types.NodeLink:
    # An input takes one wire: the new one replaces whatever fed it.
    for link in list(input_.links):
        tree.links.remove(link)
    return tree.links.new(output, input_)


def connect_to_card(
    canvas: Canvas,
    card: int,
    start: bpy.types.NodeSocket,
    drop: Point,
    scale: float,
) -> bpy.types.NodeLink | None:
    # None when the card has no socket of the wire's kind on the side the wire needs.
    want_output = not start.is_output
    index = matching_socket(canvas.boxes[card], start.bl_idname, want_output, drop, scale)
    if index is None:
        return None
    node = canvas.nodes[card]
    other = _shown(node.outputs if want_output else node.inputs)[index]
    tree = start.id_data
    return connect(tree, other, start) if want_output else connect(tree, start, other)


def cards_for(kind: str, from_output: bool) -> list[type]:
    # A wire from an output needs a card with an input of its kind, and the other way round.
    return [
        card
        for card in ADDABLE_CARDS
        if any(item == kind for item, _ in (card.INPUTS if from_output else card.OUTPUTS))
    ]


def add_linked_card(
    tree: bpy.types.NodeTree,
    card_type: str,
    start: bpy.types.NodeSocket,
    drop: Point,
    scale: float,
) -> bpy.types.Node:
    node = tree.nodes.new(card_type)
    node.location = new_card_location(drop, node.width * scale, start.is_output, scale)
    sockets = node.inputs if start.is_output else node.outputs
    other = next(socket for socket in sockets if socket.bl_idname == start.bl_idname)
    if start.is_output:
        connect(tree, start, other)
    else:
        connect(tree, other, start)
    return node
