import bpy
import numpy
import pytest
from blend_builders import box_geometry, export_glb

from wf_create.canvas.tree import ensure_canvas
from wf_create.operators.gltf import import_glb
from wf_create.services.importer import MeshPlacement, place_mesh

pytestmark = pytest.mark.blender


@pytest.fixture
def scene(registered):
    bpy.ops.wm.read_homefile(use_empty=True)
    return bpy.context.scene


@pytest.fixture
def card(scene):
    tree = ensure_canvas(bpy.data)
    return next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeMesh")


def world_bounds(obj: bpy.types.Object) -> tuple[numpy.ndarray, numpy.ndarray]:
    positions = numpy.empty(len(obj.data.vertices) * 3, dtype=numpy.float64)
    obj.data.vertices.foreach_get("co", positions)
    world = positions.reshape(-1, 3) + numpy.array(obj.location)
    return world.min(axis=0), world.max(axis=0)


def place(card, scene, tmp_path, boxes, parent=False):
    glb = export_glb(tmp_path / "result.glb", boxes, parent=parent)
    objects = import_glb(bpy.context, glb, scene)
    placement = MeshPlacement(tmp_path / "great_white-shark.png", 0.9, (1.0, 2.0, 0.0))
    return place_mesh(objects, card, scene, placement)


def test_place_mesh_scales_and_stands_on_the_ground(card, scene, tmp_path):
    generated = place(card, scene, tmp_path, [(5.0, 5.0, 3.0)])

    low, high = world_bounds(generated)
    assert high[2] - low[2] == pytest.approx(0.9)
    assert low[2] == pytest.approx(0.0, abs=1e-6)
    assert tuple(generated.location) == pytest.approx((1.0, 2.0, 0.0))
    assert (low[0] + high[0]) / 2 == pytest.approx(1.0)
    assert (low[1] + high[1]) / 2 == pytest.approx(2.0)


def test_place_mesh_shades_the_surface_smooth(card, scene, tmp_path):
    generated = place(card, scene, tmp_path, [(5.0, 5.0, 3.0)])

    assert all(face.use_smooth for face in generated.data.polygons)


def test_place_mesh_sets_the_contract(card, scene, tmp_path):
    generated = place(card, scene, tmp_path, [(0.0, 0.0, 1.0)])

    collection = bpy.data.collections["High Poly"]
    assert generated.name == "Great White Shark"
    assert generated["wf_stage"] == "create"
    assert generated["wf_source_image"] == str(tmp_path / "great_white-shark.png")
    assert generated["wf_card"] == card.name
    assert list(generated.users_collection) == [collection]
    assert collection.name in scene.collection.children


def test_place_mesh_leaves_an_existing_wf_create_collection_alone(card, scene, tmp_path):
    legacy = bpy.data.collections.new("WF Create")
    scene.collection.children.link(legacy)
    old_mesh = bpy.data.objects.new("Old Shark", bpy.data.meshes.new("Old Shark"))
    legacy.objects.link(old_mesh)

    generated = place(card, scene, tmp_path, [(0.0, 0.0, 1.0)])

    assert [item.name for item in generated.users_collection] == ["High Poly"]
    assert list(legacy.objects) == [old_mesh]
    assert legacy.name in scene.collection.children


def test_place_mesh_joins_several_meshes_and_keeps_no_imported_leftovers(card, scene, tmp_path):
    user_mesh = bpy.data.meshes.new("mine")
    user_object = bpy.data.objects.new("mine", user_mesh)
    scene.collection.objects.link(user_object)

    generated = place(card, scene, tmp_path, [(0.0, 0.0, 1.0), (3.0, 0.0, 1.0)], parent=True)

    assert {obj.name for obj in bpy.data.objects} == {"mine", generated.name}
    assert {mesh.name for mesh in bpy.data.meshes} == {"mine", generated.data.name}
    assert len(generated.data.polygons) == 24
    low, high = world_bounds(generated)
    assert high[2] - low[2] == pytest.approx(0.9)
    assert high[0] - low[0] == pytest.approx(4.0 * 0.45)
    assert list(bpy.data.collections) == [bpy.data.collections["High Poly"]]


def test_place_mesh_joins_objects_that_share_one_mesh(card, scene, tmp_path):
    shared = bpy.data.meshes.new("shared")
    vertices, faces = box_geometry((0.0, 0.0, 1.0))
    shared.from_pydata(vertices, [], faces)
    objects = [bpy.data.objects.new(f"copy {index}", shared) for index in range(2)]
    objects[1].location = (3.0, 0.0, 0.0)
    for obj in objects:
        scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    placement = MeshPlacement(tmp_path / "shark.png", 0.9, (0.0, 0.0, 0.0))

    generated = place_mesh(objects, card, scene, placement)

    assert len(generated.data.polygons) == 12
    assert {mesh.name for mesh in bpy.data.meshes} == {generated.data.name}
    assert {obj.name for obj in bpy.data.objects} == {generated.name}


def test_a_second_mesh_leaves_the_first_one_visible_and_unchanged(card, scene, tmp_path):
    first = place(card, scene, tmp_path, [(0.0, 0.0, 1.0)])
    first.location = (7.0, 8.0, 0.0)
    first.name = "My Shark"

    second = place(card, scene, tmp_path, [(0.0, 0.0, 1.0)])

    assert second.name == "Great White Shark"
    assert first.name == "My Shark"
    assert tuple(first.location) == pytest.approx((7.0, 8.0, 0.0))
    assert (first.hide_viewport, first.hide_render) == (False, False)
    assert (second.hide_viewport, second.hide_render) == (False, False)
    assert {obj.name for obj in bpy.data.collections["High Poly"].objects} == {
        "My Shark",
        "Great White Shark",
    }


def test_a_repeated_name_gets_blenders_own_suffix(card, scene, tmp_path):
    first = place(card, scene, tmp_path, [(0.0, 0.0, 1.0)])

    second = place(card, scene, tmp_path, [(0.0, 0.0, 1.0)])

    assert (first.name, second.name) == ("Great White Shark", "Great White Shark.001")


def test_place_mesh_rejects_a_file_without_mesh(card, scene, tmp_path):
    empty = bpy.data.objects.new("imported empty", None)
    scene.collection.objects.link(empty)
    placement = MeshPlacement(tmp_path / "shark.png", 1.0, (0.0, 0.0, 0.0))

    with pytest.raises(ValueError, match="no mesh"):
        place_mesh([empty], card, scene, placement)

    assert "imported empty" not in bpy.data.objects
    assert not bpy.data.meshes


def test_import_glb_reports_a_broken_file_and_keeps_nothing(scene, tmp_path):
    broken = tmp_path / "broken.glb"
    broken.write_bytes(b"not a glb")

    with pytest.raises(RuntimeError, match=r"broken\.glb"):
        import_glb(bpy.context, broken, scene)

    assert not bpy.data.objects
