import bpy
import pytest

import wf_create
from wf_create.canvas.tree import TREE_ID, ensure_canvas

pytestmark = pytest.mark.blender


@pytest.fixture
def area(registered) -> bpy.types.Area:
    bpy.ops.wm.read_homefile(use_empty=True)
    area = bpy.context.window_manager.windows[0].screen.areas[0]
    area.ui_type = TREE_ID
    area.spaces.active.node_tree = ensure_canvas(bpy.data)
    return area


def card(tree: bpy.types.NodeTree, kind: str) -> bpy.types.Node:
    return next(node for node in tree.nodes if node.bl_idname == f"WF_CreateNode{kind}")


def delete(area: bpy.types.Area, node: bpy.types.Node) -> set[str]:
    for other in node.id_data.nodes:
        other.select = other == node
    region = next(region for region in area.regions if region.type == "WINDOW")
    with bpy.context.temp_override(area=area, region=region):
        return bpy.ops.wf_create.delete_cards()


def wires(tree: bpy.types.NodeTree) -> list[tuple[str, str]]:
    return [(link.from_node.bl_label, link.to_node.bl_label) for link in tree.links]


def test_deleting_the_retopology_card_wires_3d_to_texture(area):
    tree = area.spaces.active.node_tree
    retopology = tree.nodes.new("WF_CreateNodeRetopology")
    tree.links.new(card(tree, "Mesh").outputs[0], retopology.inputs[0])
    tree.links.new(retopology.outputs[0], card(tree, "Texture").inputs[0])

    assert delete(area, retopology) == {"FINISHED"}

    assert sorted(wires(tree)) == [("3D", "Texture"), ("Image", "3D")]


def test_deleting_a_card_that_gives_something_else_leaves_no_wire(area):
    tree = area.spaces.active.node_tree

    delete(area, card(tree, "Mesh"))

    assert wires(tree) == []


def test_delete_cards_does_not_poll_outside_the_canvas(area):
    area.ui_type = "ShaderNodeTree"

    with bpy.context.temp_override(area=area):
        assert not bpy.ops.wf_create.delete_cards.poll()


def test_register_adds_x_and_delete_and_unregister_removes_them():
    def keys() -> list[str]:
        keymap = bpy.context.window_manager.keyconfigs.addon.keymaps.get("Node Editor")
        items = keymap.keymap_items if keymap else ()
        return [item.type for item in items if item.idname == "wf_create.delete_cards"]

    wf_create.register()
    added = keys()
    wf_create.unregister()

    assert added == ["X", "DEL"]
    assert keys() == []
