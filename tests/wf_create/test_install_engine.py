import shutil
from collections import namedtuple
from pathlib import Path

import bpy
import pytest

import wf_create
from wf_create import preferences, state
from wf_create.core.install_plan import ENGINE_HEADROOM_BYTES
from wf_create.core.manifest import Tier
from wf_create.core.profiles import Gpu, Profile
from wf_create.core.requirements import Machine
from wf_create.operators import install_engine
from wf_create.runtime import discover, installer, machine
from wf_create.runtime.background import QueueState

Usage = namedtuple("Usage", "total used free")


@pytest.fixture
def registered(tmp_path, monkeypatch):
    root = tmp_path / "profile" / "engine"
    monkeypatch.setattr(state, "engine_root", lambda: root)
    wf_create.register()
    bpy.context.window_manager.wf_create.accept_below_minimum = True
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


GIB = 1024


def machine_with(**changes) -> Machine:
    values = {
        "gpus": (Gpu("RTX 4090", 24 * GIB, "581.15"),),
        "ram_mib": 64 * GIB,
        "free_disk_mib": 500 * GIB,
        "system": "Windows",
        "release": "11",
        "is_64bit": True,
    }
    return Machine(**{**values, **changes})


def test_install_engine_refuses_below_minimum_without_acceptance(registered, monkeypatch):
    monkeypatch.setattr(install_engine, "_online", lambda: True)
    monkeypatch.setattr(machine, "describe_machine", lambda folder: machine_with(ram_mib=8 * GIB))
    bpy.context.window_manager.wf_create.accept_below_minimum = False

    with pytest.raises(RuntimeError, match="minimum requirements"):
        bpy.ops.wf_create.install_engine()

    assert not registered.exists()
    assert not registered.parent.exists()
    assert not state.job.snapshot().running


def test_install_engine_goes_on_below_minimum_when_the_warning_is_accepted(registered, monkeypatch):
    monkeypatch.setattr(install_engine, "_online", lambda: True)
    monkeypatch.setattr(machine, "describe_machine", lambda folder: machine_with(ram_mib=8 * GIB))
    monkeypatch.setattr(install_engine, "_check_disk", lambda *arguments: None)
    bpy.context.window_manager.wf_create.accept_below_minimum = True

    profile = install_engine._preflight(bpy.context)[1]

    assert profile is Profile.STRONG


def test_install_engine_preflight_passes_on_a_machine_meeting_the_minimums(registered, monkeypatch):
    monkeypatch.setattr(install_engine, "_online", lambda: True)
    monkeypatch.setattr(machine, "describe_machine", lambda folder: machine_with())
    monkeypatch.setattr(install_engine, "_check_disk", lambda *arguments: None)
    bpy.context.window_manager.wf_create.accept_below_minimum = False

    install_engine._preflight(bpy.context)


def test_install_engine_uses_the_chosen_folder(registered, tmp_path, monkeypatch):
    monkeypatch.undo()
    chosen = tmp_path / "big drive" / "models"
    seen: list[Path] = []

    def describe(folder: Path) -> Machine:
        seen.append(folder)
        return machine_with()

    monkeypatch.setattr(machine, "describe_machine", describe)
    monkeypatch.setattr(install_engine, "_online", lambda: True)
    monkeypatch.setattr(preferences, "engine_folder", lambda context: chosen)
    monkeypatch.setattr(state, "default_engine_root", lambda: tmp_path / "default")
    monkeypatch.setattr(shutil, "disk_usage", lambda path: Usage(10**12, 0, 0))

    with pytest.raises(RuntimeError, match="GB free"):
        bpy.ops.wf_create.install_engine()

    assert state.engine_root() == chosen / "WorkFlowEngine"
    assert state.engine_paths().root == chosen / "WorkFlowEngine"
    assert seen == [chosen / "WorkFlowEngine"]
    assert not chosen.exists()


def test_the_default_folder_is_used_when_no_folder_is_chosen(monkeypatch, tmp_path):
    monkeypatch.setattr(preferences, "engine_folder", lambda context: None)
    monkeypatch.setattr(state, "default_engine_root", lambda: tmp_path / "default")

    assert state.engine_root() == tmp_path / "default"


class RunningBackground:
    def snapshot(self):
        return QueueState(running=True)

    def stop(self) -> None:
        return None


def test_install_engine_refuses_to_run_while_background_downloads_run(registered, monkeypatch):
    monkeypatch.setattr(install_engine, "_online", lambda: True)
    monkeypatch.setattr(state, "background", RunningBackground())

    assert not install_engine.WF_CREATE_OT_install_engine.poll(bpy.context)
    with pytest.raises(RuntimeError, match="Stop the background downloads before installing"):
        install_engine._preflight(bpy.context)


def fake_install(monkeypatch, calls, fail=False):
    manifest = state.load_engine_manifest()
    monkeypatch.setattr(
        install_engine,
        "_preflight",
        lambda context: (manifest, Profile.LIGHT, "linux-x86_64"),
    )
    monkeypatch.setattr(discover, "machine_roots", lambda extra: [])

    def install(*arguments):
        calls.append(arguments[7])
        if fail:
            raise RuntimeError("boom")

    monkeypatch.setattr(installer, "install", install)
    monkeypatch.setattr(state, "start_background", lambda: calls.append("background") or True)


def test_install_engine_installs_the_core_tier_then_starts_the_background_queue(
    registered, monkeypatch
):
    calls = []
    fake_install(monkeypatch, calls)

    bpy.ops.wf_create.install_engine()
    state.job.join(5)

    assert calls == [frozenset({Tier.CORE}), "background"]


def test_install_engine_does_not_start_the_background_queue_when_the_install_fails(
    registered, monkeypatch
):
    calls = []
    fake_install(monkeypatch, calls, fail=True)

    bpy.ops.wf_create.install_engine()
    state.job.join(5)

    assert calls == [frozenset({Tier.CORE})]
    assert state.job.snapshot().error == "boom"
