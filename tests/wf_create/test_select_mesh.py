import bpy
import pytest

from wf_create.canvas.tree import ensure_canvas

pytestmark = pytest.mark.blender


@pytest.fixture
def canvas(registered):
    bpy.ops.wm.read_homefile(use_empty=True)
    return ensure_canvas(bpy.data)


def card(tree: bpy.types.NodeTree, kind: str) -> bpy.types.Node:
    return next(node for node in tree.nodes if node.bl_idname == kind)


def add_mesh(name: str) -> bpy.types.Object:
    obj = bpy.data.objects.new(name, bpy.data.meshes.new(name))
    bpy.context.scene.collection.objects.link(obj)
    return obj


@pytest.mark.parametrize("kind", ["WF_CreateNodeMesh", "WF_CreateNodeTexture"])
def test_select_mesh_selects_only_the_card_mesh_and_makes_it_active(canvas, kind):
    other = add_mesh("Other")
    other.select_set(True)
    made = add_mesh("Made")
    card(canvas, "WF_CreateNodeMesh").last_mesh = made

    result = bpy.ops.wf_create.select_mesh(tree_name=canvas.name, node_name=card(canvas, kind).name)

    assert result == {"FINISHED"}
    assert bpy.context.view_layer.objects.active == made
    assert [obj for obj in bpy.context.scene.objects if obj.select_get()] == [made]


def test_select_mesh_refuses_a_card_without_a_mesh(canvas):
    with pytest.raises(RuntimeError, match="Generate a mesh"):
        bpy.ops.wf_create.select_mesh(tree_name=canvas.name, node_name="3D")
