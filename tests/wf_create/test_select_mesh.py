import bpy
import numpy
import pytest
from mathutils import Matrix

from wf_create.canvas.tree import ensure_canvas
from wf_create.services.retopology import place_parts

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


@pytest.fixture
def cut_in_two(canvas) -> tuple[bpy.types.Object, list[bpy.types.Object]]:
    # The mesh of the 3D card and the two parts of its low poly, on the card after it.
    high = add_mesh("High")
    card(canvas, "WF_CreateNodeMesh").last_mesh = high
    retopology = canvas.nodes.new("WF_CreateNodeRetopology")
    canvas.links.new(card(canvas, "WF_CreateNodeMesh").outputs[0], retopology.inputs[0])
    points = numpy.array([(x, y, 0) for x in (0, 1, 2) for y in (0, 1)], dtype=float)
    quads, part = numpy.array([(0, 2, 3, 1), (2, 4, 5, 3)]), numpy.array([0, 1])
    return high, place_parts(high, points, quads, Matrix(), bpy.context.scene, part=part)


def test_select_mesh_of_a_low_poly_in_parts_selects_all_of_them(canvas, cut_in_two):
    high, parts = cut_in_two
    parts[1].hide_set(True)
    name = card(canvas, "WF_CreateNodeRetopology").name

    bpy.ops.wf_create.select_mesh(tree_name=canvas.name, node_name=name)

    assert set(bpy.context.selected_objects) == set(parts)
    assert bpy.context.view_layer.objects.active == parts[0]
    assert high.hide_get()


def test_select_mesh_hides_all_the_parts_that_cover_it(canvas, cut_in_two):
    high, parts = cut_in_two
    name = card(canvas, "WF_CreateNodeMesh").name

    bpy.ops.wf_create.select_mesh(tree_name=canvas.name, node_name=name)

    assert bpy.context.selected_objects == [high]
    assert all(part.hide_get() for part in parts)


def test_select_mesh_refuses_a_card_without_a_mesh(canvas):
    with pytest.raises(RuntimeError, match="Generate a mesh"):
        bpy.ops.wf_create.select_mesh(tree_name=canvas.name, node_name="3D")
