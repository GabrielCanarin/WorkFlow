import bpy
import pytest

from wf_reference.core import contract

pytestmark = pytest.mark.blender


def test_import_image_creates_reference_empty_in_stage_collection(scene, make_image):
    path = make_image("robot", 200, 100)

    result = bpy.ops.wf_reference.import_image(filepath=str(path))

    assert result == {"FINISHED"}
    reference = bpy.data.objects["REF_robot"]
    assert reference.empty_display_type == "IMAGE"
    assert reference.data.size[:] == (200, 100)
    assert reference.name in bpy.data.collections[contract.COLLECTION_NAME].objects


def test_import_image_applies_scene_settings(scene, make_image):
    scene.wf_reference.target_height = 3.0
    scene.wf_reference.opacity = 0.25
    path = make_image("tall", 100, 200)

    bpy.ops.wf_reference.import_image(filepath=str(path))

    reference = bpy.data.objects["REF_tall"]
    assert reference.empty_display_size == pytest.approx(3.0)
    assert reference.location.z == pytest.approx(1.5)
    assert reference.color[3] == pytest.approx(0.25)
    assert reference.use_empty_image_alpha


def test_import_image_marks_reference_with_stage_contract(scene, make_image):
    path = make_image("marked", 64, 64)

    bpy.ops.wf_reference.import_image(filepath=str(path))

    reference = bpy.data.objects["REF_marked"]
    assert reference[contract.STAGE_KEY] == contract.STAGE
    assert reference[contract.SOURCE_IMAGE_KEY] == str(path)


def test_import_image_makes_reference_the_only_selected_active_object(scene, make_image):
    path = make_image("active", 64, 64)

    bpy.ops.wf_reference.import_image(filepath=str(path))

    reference = bpy.data.objects["REF_active"]
    assert bpy.context.view_layer.objects.active == reference
    assert [obj.name for obj in bpy.context.selected_objects] == [reference.name]


def test_import_image_twice_reuses_collection_and_image(scene, make_image):
    path = make_image("twice", 64, 64)

    bpy.ops.wf_reference.import_image(filepath=str(path))
    bpy.ops.wf_reference.import_image(filepath=str(path))

    assert len(bpy.data.collections) == 1
    assert len(bpy.data.images) == 1
    assert len(bpy.data.collections[contract.COLLECTION_NAME].objects) == 2


def test_import_image_unsupported_file_cancels_without_creating_objects(scene, tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("not an image")

    with pytest.raises(RuntimeError, match="Unsupported image type"):
        bpy.ops.wf_reference.import_image(filepath=str(path))

    assert len(bpy.data.objects) == 0


def test_import_image_missing_file_cancels_without_creating_objects(scene, tmp_path):
    with pytest.raises(RuntimeError, match="Could not load image"):
        bpy.ops.wf_reference.import_image(filepath=str(tmp_path / "missing.png"))

    assert len(bpy.data.objects) == 0
