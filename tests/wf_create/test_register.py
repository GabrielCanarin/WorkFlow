import bpy

import wf_create


def test_register_and_unregister_leave_no_scene_property():
    wf_create.register()
    assert hasattr(bpy.types.Scene, "wf_create")
    wf_create.unregister()
    assert not hasattr(bpy.types.Scene, "wf_create")
