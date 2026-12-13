import bpy
import numpy
import pytest
from blend_builders import export_glb, save_image

from wf_create.canvas.tree import ensure_canvas
from wf_create.operators.generate import import_glb
from wf_create.services.importer import VersionPlacement, place_version, show_version
from wf_create.services.subject import mask_rows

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
    placement = VersionPlacement(tmp_path / "great_white-shark.png", 0.9, (1.0, 2.0, 0.0))
    return place_version(objects, card, scene, placement)


def test_import_version_scales_and_stands_on_the_ground(card, scene, tmp_path):
    version = place(card, scene, tmp_path, [(5.0, 5.0, 3.0)])

    low, high = world_bounds(version)
    assert high[2] - low[2] == pytest.approx(0.9)
    assert low[2] == pytest.approx(0.0, abs=1e-6)
    assert tuple(version.location) == pytest.approx((1.0, 2.0, 0.0))
    assert (low[0] + high[0]) / 2 == pytest.approx(1.0)
    assert (low[1] + high[1]) / 2 == pytest.approx(2.0)


def test_import_version_sets_the_contract(card, scene, tmp_path):
    version = place(card, scene, tmp_path, [(0.0, 0.0, 1.0)])

    collection = bpy.data.collections["WF Create"]
    assert version.name == "Great White Shark v1"
    assert version["wf_stage"] == "create"
    assert version["wf_source_image"] == str(tmp_path / "great_white-shark.png")
    assert version["wf_version"] == 1
    assert version["wf_card"] == card.name
    assert list(version.users_collection) == [collection]
    assert collection.name in scene.collection.children
    assert [(entry.version, entry.object) for entry in card.versions] == [(1, version)]
    assert card.chosen == 1


def test_import_version_joins_several_meshes_and_keeps_no_imported_leftovers(card, scene, tmp_path):
    user_mesh = bpy.data.meshes.new("mine")
    user_object = bpy.data.objects.new("mine", user_mesh)
    scene.collection.objects.link(user_object)

    version = place(card, scene, tmp_path, [(0.0, 0.0, 1.0), (3.0, 0.0, 1.0)], parent=True)

    assert {obj.name for obj in bpy.data.objects} == {"mine", version.name}
    assert {mesh.name for mesh in bpy.data.meshes} == {"mine", version.data.name}
    assert len(version.data.polygons) == 24
    low, high = world_bounds(version)
    assert high[2] - low[2] == pytest.approx(0.9)
    assert high[0] - low[0] == pytest.approx(4.0 * 0.45)
    assert list(bpy.data.collections) == [bpy.data.collections["WF Create"]]


def test_a_new_version_hides_the_previous_one(card, scene, tmp_path):
    first = place(card, scene, tmp_path, [(0.0, 0.0, 1.0)])

    second = place(card, scene, tmp_path, [(0.0, 0.0, 1.0)])

    assert second.name == "Great White Shark v2"
    assert card.chosen == 2
    assert (first.hide_viewport, first.hide_render) == (True, True)
    assert (second.hide_viewport, second.hide_render) == (False, False)


def test_show_version_leaves_exactly_one_visible(card, scene, tmp_path):
    first = place(card, scene, tmp_path, [(0.0, 0.0, 1.0)])
    second = place(card, scene, tmp_path, [(0.0, 0.0, 1.0)])

    show_version(card, 1)

    assert card.chosen == 1
    assert (first.hide_viewport, first.hide_render) == (False, False)
    assert (second.hide_viewport, second.hide_render) == (True, True)


def test_import_version_rejects_a_file_without_mesh(card, scene, tmp_path):
    empty = bpy.data.objects.new("imported empty", None)
    scene.collection.objects.link(empty)
    placement = VersionPlacement(tmp_path / "shark.png", 1.0, (0.0, 0.0, 0.0))

    with pytest.raises(ValueError, match="no mesh"):
        place_version([empty], card, scene, placement)

    assert "imported empty" not in bpy.data.objects
    assert len(card.versions) == 0


def test_mask_rows_reads_the_subject_rows_top_down(scene, tmp_path):
    mask = save_image(tmp_path / "mask.png", 8, 20, white_rows=range(2, 12))
    images_before = len(bpy.data.images)

    rows = mask_rows(mask)

    assert rows == (2, 11, 20)
    assert len(bpy.data.images) == images_before


def test_mask_rows_rejects_an_empty_mask(scene, tmp_path):
    mask = save_image(tmp_path / "mask.png", 8, 20)

    with pytest.raises(ValueError, match="empty"):
        mask_rows(mask)

    assert not bpy.data.images


def test_import_glb_reports_a_broken_file_and_keeps_nothing(scene, tmp_path):
    broken = tmp_path / "broken.glb"
    broken.write_bytes(b"not a glb")

    with pytest.raises(RuntimeError, match=r"broken\.glb"):
        import_glb(bpy.context, broken, scene)

    assert not bpy.data.objects
