import shutil
from collections import namedtuple

import bpy
import pytest

import wf_create
from wf_create import state
from wf_create.core.install_plan import ENGINE_HEADROOM_BYTES
from wf_create.operators import install_engine

Usage = namedtuple("Usage", "total used free")


@pytest.fixture
def registered(tmp_path, monkeypatch):
    root = tmp_path / "profile" / "engine"
    monkeypatch.setattr(state, "engine_root", lambda: root)
    wf_create.register()
    yield root
    wf_create.unregister()


def test_install_engine_cancels_when_online_access_is_off(registered, monkeypatch):
    monkeypatch.setattr(install_engine, "_online", lambda: False)

    with pytest.raises(RuntimeError, match="Allow Online Access"):
        bpy.ops.wf_create.install_engine()

    assert not registered.exists()
    assert not registered.parent.exists()


def test_install_engine_cancels_when_disk_space_is_short(registered, monkeypatch):
    monkeypatch.setattr(install_engine, "_online", lambda: True)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: Usage(10**12, 10**12 - 10**9, 10**9))

    with pytest.raises(RuntimeError, match=r"GB"):
        bpy.ops.wf_create.install_engine()

    assert not registered.exists()
    assert not state.job.snapshot().running


def test_install_engine_disk_message_names_the_gigabytes_needed(registered, monkeypatch):
    monkeypatch.setattr(install_engine, "_online", lambda: True)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: Usage(10**12, 0, 0))

    with pytest.raises(RuntimeError) as error:
        bpy.ops.wf_create.install_engine()

    headroom_gb = ENGINE_HEADROOM_BYTES / 1024**3
    assert f"{headroom_gb:.0f}" in str(error.value)
    assert "0.0 GB free" in str(error.value)


def test_install_engine_cancels_on_an_unsupported_platform(registered, monkeypatch):
    monkeypatch.setattr(install_engine, "_online", lambda: True)
    monkeypatch.setattr(install_engine, "_platform", lambda: "")

    with pytest.raises(RuntimeError, match="not supported"):
        bpy.ops.wf_create.install_engine()

    assert not registered.exists()
