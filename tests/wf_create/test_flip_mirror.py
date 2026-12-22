import bpy
import pytest

pytestmark = pytest.mark.blender


@pytest.mark.usefixtures("clean_scene", "registered")
def test_flip_mirror_keeps_the_other_side_of_that_axis_alone():
    bpy.ops.mesh.primitive_cube_add()
    settings = bpy.context.object.wf_create_retopology

    assert bpy.ops.wf_create.flip_mirror(axis=2) == {"FINISHED"}
    assert list(settings.mirror_below) == [False, True, True]

    bpy.ops.wf_create.flip_mirror(axis=2)
    assert list(settings.mirror_below) == [False, True, False]


@pytest.mark.usefixtures("clean_scene", "registered")
def test_flip_mirror_needs_one_selected_mesh():
    assert not bpy.ops.wf_create.flip_mirror.poll()
