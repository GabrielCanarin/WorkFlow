import shutil
from collections import namedtuple
from pathlib import Path

import bpy
import pytest

import wf_create
from wf_create import preferences, state
from wf_create.core.install_plan import ENGINE_HEADROOM_BYTES
from wf_create.core.profiles import Profile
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


class RunningSession:
    def running(self) -> bool:
        return True

    def stop(self) -> None:
        return None


def test_install_engine_refuses_to_run_while_the_engine_runs(registered, monkeypatch):
    monkeypatch.setattr(install_engine, "_online", lambda: True)
    monkeypatch.setattr(state, "session", RunningSession())

    assert not install_engine.WF_CREATE_OT_install_engine.poll(bpy.context)
    with pytest.raises(RuntimeError, match="Stop the engine before installing"):
        install_engine._preflight(bpy.context)


def test_install_engine_preflight_honors_a_changed_profile_override(registered, monkeypatch):
    monkeypatch.setattr(install_engine, "_online", lambda: True)
    monkeypatch.setattr(install_engine, "_check_disk", lambda manifest, profile, platform: None)
    monkeypatch.setattr(preferences, "profile_override", lambda context: None)
    first = install_engine._preflight(bpy.context)[1]
    monkeypatch.setattr(preferences, "profile_override", lambda context: Profile.STRONG)

    second = install_engine._preflight(bpy.context)[1]

    assert first != Profile.STRONG
    assert second == Profile.STRONG


def test_install_engine_reports_an_unreadable_manifest(registered, monkeypatch):
    monkeypatch.setattr(install_engine, "_online", lambda: True)

    def broken():
        raise OSError("engine.toml is missing")

    monkeypatch.setattr(state, "load_engine_manifest", broken)

    with pytest.raises(RuntimeError, match=r"engine\.toml is missing"):
        bpy.ops.wf_create.install_engine()


def test_nearest_existing_stops_at_the_filesystem_root(monkeypatch):
    calls: list[Path] = []

    def never_exists(self: Path) -> bool:
        calls.append(self)
        assert len(calls) < 50, "walked past the root"
        return False

    monkeypatch.setattr(Path, "exists", never_exists)

    assert install_engine._nearest_existing(Path("/a/b")) == Path("/")
