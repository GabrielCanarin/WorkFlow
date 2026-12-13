import bpy
import pytest

import wf_create
from wf_create import state
from wf_create.core.profiles import Gpu
from wf_create.runtime import gpu


@pytest.fixture
def registered():
    wf_create.register()
    yield
    wf_create.unregister()


def test_detect_profile_stores_profile_and_reason(registered, clean_scene, monkeypatch):
    monkeypatch.setattr(gpu, "query_gpus", lambda: [Gpu("RTX 4090", 24576, "581.15")])

    result = bpy.ops.wf_create.detect_profile()

    settings = bpy.context.window_manager.wf_create
    assert result == {"FINISHED"}
    assert settings.profile == "STRONG"
    assert "RTX 4090" in settings.profile_reason
    assert settings.gpu_found


def test_detect_profile_without_gpu_warns_and_picks_light(registered, clean_scene, monkeypatch):
    monkeypatch.setattr(gpu, "query_gpus", lambda: [])

    bpy.ops.wf_create.detect_profile()

    settings = bpy.context.window_manager.wf_create
    assert settings.profile == "LIGHT"
    assert not settings.gpu_found
    assert "untested GPU" in settings.profile_reason
    assert state.job is not None
