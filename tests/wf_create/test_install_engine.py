import shutil
import threading
import time
from collections import namedtuple
from dataclasses import replace
from pathlib import Path

import bpy
import pytest

import wf_create
from wf_create import completion, preferences, state
from wf_create.core.install_plan import ENGINE_HEADROOM_BYTES, install_steps
from wf_create.core.manifest import CORE_TIERS, Tier
from wf_create.core.profiles import Gpu, Profile
from wf_create.core.requirements import Machine
from wf_create.operators import install_engine
from wf_create.runtime import discover, installer, machine
from wf_create.runtime.background import QueueState
from wf_create.runtime.files import DownloadCancelled
from wf_create.runtime.install_state import update_state

Usage = namedtuple("Usage", "total used free")


@pytest.fixture
def registered(registered):
    bpy.context.window_manager.wf_create.accept_below_minimum = True
    return registered


def test_install_engine_cancels_when_online_access_is_off(registered, monkeypatch):
    monkeypatch.setattr(state, "online", lambda: False)

    with pytest.raises(RuntimeError, match="Allow Online Access"):
        bpy.ops.wf_create.install_engine()

    assert not registered.exists()
    assert not registered.parent.exists()


def test_install_engine_cancels_when_disk_space_is_short(registered, monkeypatch):
    monkeypatch.setattr(state, "online", lambda: True)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: Usage(10**12, 10**12 - 10**9, 10**9))

    with pytest.raises(RuntimeError, match=r"GB"):
        bpy.ops.wf_create.install_engine()

    assert not registered.exists()
    assert not state.job.snapshot().running


def test_install_engine_disk_message_names_the_gigabytes_needed(registered, monkeypatch):
    monkeypatch.setattr(state, "online", lambda: True)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: Usage(10**12, 0, 0))

    with pytest.raises(RuntimeError) as error:
        bpy.ops.wf_create.install_engine()

    headroom_gb = ENGINE_HEADROOM_BYTES / 1024**3
    assert f"{headroom_gb:.0f}" in str(error.value)
    assert "0.0 GB free" in str(error.value)


def test_install_engine_does_not_count_model_files_the_user_already_has(
    registered, monkeypatch, tmp_path
):
    monkeypatch.setattr(state, "online", lambda: True)
    manifest = state.load_engine_manifest()
    profile = Profile.STANDARD
    monkeypatch.setattr(install_engine.detection, "check_machine", lambda context: profile)
    owned = tmp_path / "model.safetensors"
    owned.write_bytes(b"weights")
    models = [model for model in manifest.models if profile in model.profiles]
    state.engine_paths().root.mkdir(parents=True)
    update_state(
        state.engine_paths(),
        lambda stored: replace(stored, reused={model.id: str(owned) for model in models}),
    )
    others = sum(
        file.size
        for file in install_engine.files_for(manifest, profile, "windows-x86_64", CORE_TIERS)
        if file not in models
    )
    free = others + ENGINE_HEADROOM_BYTES + 1
    monkeypatch.setattr(shutil, "disk_usage", lambda path: Usage(10**13, 0, free))

    install_engine._check_disk(manifest, profile, "windows-x86_64")


def test_install_engine_cancels_on_an_unsupported_platform(registered, monkeypatch):
    monkeypatch.setattr(state, "online", lambda: True)
    monkeypatch.setattr(state, "platform_name", lambda: "")

    with pytest.raises(RuntimeError, match="not supported"):
        bpy.ops.wf_create.install_engine()

    assert not registered.exists()


class RunningSession:
    def running(self) -> bool:
        return True

    def stop(self) -> None:
        return None


def test_install_engine_refuses_to_run_while_the_engine_runs(registered, monkeypatch):
    monkeypatch.setattr(state, "online", lambda: True)
    monkeypatch.setattr(state, "session", RunningSession())

    assert not install_engine.WF_CREATE_OT_install_engine.poll(bpy.context)
    with pytest.raises(RuntimeError, match="Stop the engine before installing"):
        install_engine._preflight(bpy.context)


def test_install_engine_preflight_honors_a_changed_profile_override(registered, monkeypatch):
    monkeypatch.setattr(state, "online", lambda: True)
    monkeypatch.setattr(install_engine, "_check_disk", lambda manifest, profile, platform: None)
    monkeypatch.setattr(preferences, "profile_override", lambda context: None)
    first = install_engine._preflight(bpy.context)[1]
    monkeypatch.setattr(preferences, "profile_override", lambda context: Profile.STRONG)

    second = install_engine._preflight(bpy.context)[1]

    assert first != Profile.STRONG
    assert second == Profile.STRONG


def test_install_engine_reports_an_unreadable_manifest(registered, monkeypatch):
    monkeypatch.setattr(state, "online", lambda: True)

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
    monkeypatch.setattr(state, "online", lambda: True)
    monkeypatch.setattr(machine, "describe_machine", lambda folder: machine_with(ram_mib=8 * GIB))
    bpy.context.window_manager.wf_create.accept_below_minimum = False

    with pytest.raises(RuntimeError, match="minimum requirements"):
        bpy.ops.wf_create.install_engine()

    assert not registered.exists()
    assert not registered.parent.exists()
    assert not state.job.snapshot().running


def test_install_engine_goes_on_below_minimum_when_the_warning_is_accepted(registered, monkeypatch):
    monkeypatch.setattr(state, "online", lambda: True)
    monkeypatch.setattr(machine, "describe_machine", lambda folder: machine_with(ram_mib=8 * GIB))
    monkeypatch.setattr(install_engine, "_check_disk", lambda *arguments: None)
    bpy.context.window_manager.wf_create.accept_below_minimum = True

    profile = install_engine._preflight(bpy.context)[1]

    assert profile is Profile.STRONG


def test_install_engine_preflight_passes_on_a_machine_meeting_the_minimums(registered, monkeypatch):
    monkeypatch.setattr(state, "online", lambda: True)
    monkeypatch.setattr(machine, "describe_machine", lambda folder: machine_with())
    monkeypatch.setattr(install_engine, "_check_disk", lambda *arguments: None)
    bpy.context.window_manager.wf_create.accept_below_minimum = False

    install_engine._preflight(bpy.context)


def test_install_engine_preflight_measures_the_disk_a_resumed_install_still_needs(
    registered, monkeypatch
):
    monkeypatch.setattr(state, "online", lambda: True)
    monkeypatch.setattr(
        machine, "describe_machine", lambda folder: machine_with(free_disk_mib=30 * GIB)
    )
    measured = []
    monkeypatch.setattr(install_engine, "_check_disk", lambda *arguments: measured.append(True))
    bpy.context.window_manager.wf_create.accept_below_minimum = False

    install_engine._preflight(bpy.context)

    assert measured == [True]


class RunningBackground:
    def snapshot(self):
        return QueueState(running=True)

    def stop(self) -> None:
        return None


def test_install_engine_refuses_to_run_while_background_downloads_run(registered, monkeypatch):
    monkeypatch.setattr(state, "online", lambda: True)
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

    def install(request, run, report, cancelled):
        calls.append(request.tiers)
        if fail:
            raise RuntimeError("boom")

    monkeypatch.setattr(installer, "install", install)


class QueueDouble:
    started: list[tuple[str, object]] = []

    def __init__(self, files, paths, updates=None, idle=None, unload=None) -> None:
        self.paths = paths

    def start(self) -> bool:
        QueueDouble.started.append((threading.current_thread().name, self.paths))
        return True

    def snapshot(self):
        return QueueState()

    def stop(self) -> None:
        return None

    def alive(self) -> bool:
        return False


def finished_core_state(profile: Profile = Profile.LIGHT):
    manifest = state.load_engine_manifest()
    platform = "linux-x86_64"
    paths = state.engine_paths()
    done = frozenset(
        step.id for step in install_steps(manifest, profile, platform, frozenset(), CORE_TIERS)
    )
    paths.root.mkdir(parents=True, exist_ok=True)
    update_state(paths, lambda current: replace(current, done=done, profile=profile.value))


def test_install_engine_installs_the_core_tier_and_leaves_the_queue_to_the_main_thread(
    registered, monkeypatch
):
    calls = []
    fake_install(monkeypatch, calls)

    bpy.ops.wf_create.install_engine()
    state.job.join(5)

    assert calls[0] is not None
    assert [call for call in calls if call == CORE_TIERS]
    assert state.background is None
    assert len(calls) == 1


def test_install_engine_starts_the_queue_on_the_main_thread_once_the_job_is_done(
    registered, monkeypatch
):
    calls = []
    QueueDouble.started = []
    fake_install(monkeypatch, calls)
    manifest = state.load_engine_manifest()
    extra = replace(
        manifest.models[0], id="extra", target="ComfyUI/models/extra.bin", tier=Tier.EXTRA
    )
    monkeypatch.setattr(
        state, "load_engine_manifest", lambda: replace(manifest, models=(*manifest.models, extra))
    )
    monkeypatch.setattr(state, "BackgroundDownloads", QueueDouble)
    worker_threads: list[str] = []
    real_engine_paths = state.engine_paths

    def watched_paths():
        worker_threads.append(threading.current_thread().name)
        return real_engine_paths()

    monkeypatch.setattr(state, "engine_paths", watched_paths)

    bpy.ops.wf_create.install_engine()
    finished_core_state()
    state.job.join(5)

    assert completion.poll() is None

    assert QueueDouble.started == [(threading.main_thread().name, real_engine_paths())]
    assert set(worker_threads) == {threading.main_thread().name}


def test_the_publisher_waits_while_the_install_still_runs(registered, monkeypatch):
    calls = []
    release = threading.Event()
    fake_install(monkeypatch, calls)
    monkeypatch.setattr(
        installer, "install", lambda *arguments: release.wait(5) or calls.append("done")
    )

    bpy.ops.wf_create.install_engine()
    interval = completion.poll()
    release.set()
    state.job.join(5)

    assert interval == completion._POLL_SECONDS


def test_install_engine_does_not_start_the_background_queue_when_the_install_fails(
    registered, monkeypatch
):
    calls = []
    QueueDouble.started = []
    fake_install(monkeypatch, calls, fail=True)
    monkeypatch.setattr(state, "BackgroundDownloads", QueueDouble)

    bpy.ops.wf_create.install_engine()
    state.job.join(5)
    completion.poll()

    assert calls[0] == CORE_TIERS
    assert state.job.snapshot().error == "boom"
    assert QueueDouble.started == []


def test_the_engine_root_is_the_automatic_per_user_folder(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))

    assert state.engine_root() == tmp_path / "WorkFlow" / "Engine"
    assert state.engine_paths().root == tmp_path / "WorkFlow" / "Engine"


def test_install_engine_measures_the_disk_of_the_engine_root(registered, monkeypatch):
    seen: list[Path] = []

    def describe(folder: Path) -> Machine:
        seen.append(folder)
        return machine_with()

    monkeypatch.setattr(machine, "describe_machine", describe)
    monkeypatch.setattr(state, "online", lambda: True)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: Usage(10**12, 0, 0))

    with pytest.raises(RuntimeError, match="GB free"):
        bpy.ops.wf_create.install_engine()

    assert seen == [registered]
    assert not registered.exists()


def test_the_install_completion_survives_opening_a_file_during_the_install(registered, monkeypatch):
    calls = []
    QueueDouble.started = []
    release = threading.Event()
    fake_install(monkeypatch, calls)
    manifest = state.load_engine_manifest()
    extra = replace(
        manifest.models[0], id="extra", target="ComfyUI/models/extra.bin", tier=Tier.EXTRA
    )
    monkeypatch.setattr(
        state, "load_engine_manifest", lambda: replace(manifest, models=(*manifest.models, extra))
    )
    monkeypatch.setattr(state, "BackgroundDownloads", QueueDouble)
    monkeypatch.setattr(installer, "install", lambda *arguments: release.wait(5))
    bpy.ops.wf_create.install_engine()

    bpy.ops.wm.read_homefile(use_empty=True)
    finished_core_state()
    release.set()
    state.job.join(5)

    assert bpy.app.timers.is_registered(completion.poll)
    assert completion.poll() is None
    assert [thread for thread, _ in QueueDouble.started] == [threading.main_thread().name]


def test_unregister_removes_the_completion_timer(registered, monkeypatch):
    calls = []
    fake_install(monkeypatch, calls)
    bpy.ops.wf_create.install_engine()
    state.job.join(5)
    assert bpy.app.timers.is_registered(completion.poll)

    wf_create.unregister()

    assert not bpy.app.timers.is_registered(completion.poll)
    wf_create.register()


def test_the_cancel_button_stops_the_running_install(registered, monkeypatch):
    seen = []
    started = threading.Event()
    fake_install(monkeypatch, [])

    def install(request, run, report, cancelled):
        started.set()
        while not cancelled():
            time.sleep(0.01)
        seen.append("stopped")
        raise DownloadCancelled("cancelled")

    monkeypatch.setattr(installer, "install", install)
    bpy.ops.wf_create.install_engine()
    started.wait(5)

    bpy.ops.wf_create.cancel_install()
    state.job.join(5)

    assert seen == ["stopped"]
    assert state.job.snapshot().message == "Cancelled"


def test_the_install_operator_is_execute_only_so_blender_can_autosave(registered):
    assert "invoke" not in vars(install_engine.WF_CREATE_OT_install_engine)
    assert "modal" not in vars(install_engine.WF_CREATE_OT_install_engine)
