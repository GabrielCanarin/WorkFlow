from pathlib import Path

import bpy
import pytest

import wf_create
from wf_create import preferences


@pytest.fixture
def registered():
    wf_create.register()
    created = bpy.context.preferences.addons.new()
    created.module = wf_create.__name__
    yield
    bpy.context.preferences.addons.remove(created)
    wf_create.unregister()


def test_model_folders_are_added_and_removed_in_the_preferences(registered):
    entry = preferences.addon_preferences(bpy.context)

    bpy.ops.wf_create.add_model_folder(directory="/data/models")
    bpy.ops.wf_create.add_model_folder(directory="/more/models")
    bpy.ops.wf_create.remove_model_folder(index=0)

    assert [folder.path for folder in entry.extra_model_folders] == ["/more/models"]
    assert preferences.extra_model_folders(bpy.context) == [Path("/more/models")]


def test_model_folders_are_empty_by_default(registered):
    assert preferences.extra_model_folders(bpy.context) == []
