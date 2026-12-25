import bpy
import pytest

import wf_create
from wf_create.canvas.tree import ensure_canvas
from wf_create.core.wiring import DROP_TOP, Box
from wf_create.services.canvas_wiring import (
    Canvas,
    cards_for,
    connect,
    connect_to_card,
    read_canvas,
)

pytestmark = pytest.mark.blender

IMAGE = "WF_CreateSocketImage"
MESH = "WF_CreateSocketMesh"
PARTS = "WF_CreateSocketParts"


@pytest.fixture
def canvas(registered):
    bpy.ops.wm.read_homefile(use_empty=True)
    return ensure_canvas(bpy.data)


def card(tree: bpy.types.NodeTree, kind: str) -> bpy.types.Node:
    return next(node for node in tree.nodes if node.bl_idname == kind)


def add_wired(tree: bpy.types.NodeTree, node: bpy.types.Node, from_output: bool, kind: str):
    sockets = node.outputs if from_output else node.inputs
    return bpy.ops.wf_create.add_linked_card(
        tree_name=tree.name,
        node_name=node.name,
        socket_id=sockets[0].identifier,
        from_output=from_output,
        card=kind,
        x=400.0,
        y=-200.0,
    )


@pytest.mark.parametrize(
    ("kind", "from_output", "expected"),
    [
        (IMAGE, True, ["Parts", "Views", "3D"]),
        (IMAGE, False, ["Image", "Views"]),
        (MESH, True, ["Retopology", "Texture"]),
        (MESH, False, ["3D", "Retopology"]),
        (PARTS, True, []),
        (PARTS, False, ["Parts"]),
    ],
)
def test_cards_for_lists_the_cards_that_take_the_wire(registered, kind, from_output, expected):
    assert [card.bl_label for card in cards_for(kind, from_output)] == expected


def test_read_canvas_lists_open_cards_with_their_socket_kinds(canvas):
    card(canvas, "WF_CreateNodeTexture").hide = True

    result = read_canvas(canvas, 1.0)

    assert [node.bl_idname for node in result.nodes] == ["WF_CreateNodeImage", "WF_CreateNodeMesh"]
    assert [(box.outputs, box.inputs) for box in result.boxes] == [
        ((IMAGE,), ()),
        ((MESH,), (IMAGE,)),
    ]


def test_connect_replaces_the_wire_that_fed_the_input(canvas):
    image = card(canvas, "WF_CreateNodeImage")
    mesh = card(canvas, "WF_CreateNodeMesh")
    other = canvas.nodes.new("WF_CreateNodeImage")

    connect(canvas, other.outputs[0], mesh.inputs[0])

    assert [link.from_node for link in mesh.inputs[0].links] == [other]
    assert not image.outputs[0].is_linked


def test_connect_to_card_wires_a_dropped_output_to_the_card_input(canvas):
    image = card(canvas, "WF_CreateNodeImage")
    parts = canvas.nodes.new("WF_CreateNodeParts")
    boxes = [Box(0, -100, 200, 0, (IMAGE,), ()), Box(400, -300, 640, 0, (PARTS,), (IMAGE,))]

    link = connect_to_card(Canvas([image, parts], boxes), 1, image.outputs[0], (420, -280), 1.0)

    assert (link.from_node, link.to_node) == (image, parts)


def test_connect_to_card_wires_a_dropped_input_from_the_card_output(canvas):
    image = canvas.nodes.new("WF_CreateNodeImage")
    parts = canvas.nodes.new("WF_CreateNodeParts")
    boxes = [Box(0, -100, 200, 0, (IMAGE,), ()), Box(400, -300, 640, 0, (PARTS,), (IMAGE,))]

    link = connect_to_card(Canvas([image, parts], boxes), 0, parts.inputs[0], (100, -50), 1.0)

    assert (link.from_node, link.to_node) == (image, parts)


def test_connect_to_card_skips_a_card_without_that_kind(canvas):
    image = card(canvas, "WF_CreateNodeImage")
    texture = card(canvas, "WF_CreateNodeTexture")
    boxes = [Box(0, -100, 200, 0, (IMAGE,), ()), Box(400, -300, 640, 0, (), (MESH,))]
    links = len(canvas.links)

    link = connect_to_card(Canvas([image, texture], boxes), 1, image.outputs[0], (420, -280), 1.0)

    assert link is None
    assert len(canvas.links) == links


def test_add_linked_card_from_an_output_adds_the_card_wired_to_the_right(canvas):
    image = card(canvas, "WF_CreateNodeImage")

    assert add_wired(canvas, image, True, "WF_CreateNodeParts") == {"FINISHED"}

    parts = card(canvas, "WF_CreateNodeParts")
    assert [link.from_node for link in parts.inputs[0].links] == [image]
    assert tuple(parts.location) == pytest.approx((400.0, -200.0 + DROP_TOP))
    assert canvas.nodes.active == parts
    assert [node for node in canvas.nodes if node.select] == [parts]


def test_add_linked_card_from_an_input_adds_the_feeding_card_to_the_left(canvas):
    mesh = card(canvas, "WF_CreateNodeMesh")
    canvas.links.remove(mesh.inputs[0].links[0])

    assert add_wired(canvas, mesh, False, "WF_CreateNodeImage") == {"FINISHED"}

    added = canvas.nodes.active
    assert added.bl_idname == "WF_CreateNodeImage"
    assert [link.to_node for link in added.outputs[0].links] == [mesh]
    assert added.location.x == pytest.approx(400.0 - added.width)


def test_add_linked_card_cancels_when_the_card_is_gone(canvas):
    image = card(canvas, "WF_CreateNodeImage")
    before = len(canvas.nodes)
    canvas.nodes.remove(image)

    with pytest.raises(RuntimeError, match="drag the wire again"):
        bpy.ops.wf_create.add_linked_card(
            tree_name=canvas.name,
            node_name="Image",
            socket_id="Image",
            from_output=True,
            card="WF_CreateNodeParts",
        )

    assert len(canvas.nodes) == before - 1


def drag_keymap_items() -> list[bpy.types.KeyMapItem]:
    keymap = bpy.context.window_manager.keyconfigs.addon.keymaps.get("Node Editor")
    if keymap is None:
        return []
    return [item for item in keymap.keymap_items if item.idname == "wf_create.link_drag"]


def test_register_adds_the_wire_drag_and_unregister_removes_it():
    wf_create.register()
    items = drag_keymap_items()
    wf_create.unregister()

    [item] = items
    assert (item.type, item.value, item.ctrl, item.shift, item.alt) == (
        "LEFTMOUSE",
        "CLICK_DRAG",
        False,
        False,
        False,
    )
    assert drag_keymap_items() == []
