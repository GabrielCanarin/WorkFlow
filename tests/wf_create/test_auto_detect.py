from dataclasses import replace

import bpy
import pytest

import wf_create
from wf_create import detection, properties, state
from wf_create.core.install_plan import EngineStatus
from wf_create.core.profiles import Gpu
from wf_create.core.requirements import Level, Machine
from wf_create.runtime import machine

GIB = 1024


@pytest.fixture
def registered(tmp_path, monkeypatch):
    monkeypatch.setattr(state, "engine_root", lambda: tmp_path / "engine")
    wf_create.register()
    yield
    wf_create.unregister()


def weak_machine() -> Machine:
    return Machine(
        gpus=(Gpu("RTX 3050", 6 * GIB, "575.10"),),
        ram_mib=16 * GIB,
        free_disk_mib=200 * GIB,
        system="Windows",
        release="10",
        is_64bit=True,
    )


def test_the_automatic_check_is_a_one_shot_timer_that_register_adds(registered):
    assert bpy.app.timers.is_registered(detection.detect_once)


def test_unregister_removes_the_automatic_check_before_it_ran(registered):
    wf_create.unregister()

    assert not bpy.app.timers.is_registered(detection.detect_once)
    wf_create.register()


def test_the_automatic_check_stores_findings_and_profile(registered, monkeypatch):
    strong = replace(weak_machine(), gpus=(Gpu("RTX 4090", 24576, "581.15"),))
    monkeypatch.setattr(machine, "describe_machine", lambda folder: strong)
    settings = bpy.context.window_manager.wf_create
    assert not settings.detected

    again = detection.detect_once()

    findings = properties.stored_findings(settings)
    assert again is None
    assert settings.detected
    assert [finding.item for finding in findings] == ["GPU", "Driver", "RAM", "Disk", "System"]
    assert findings[2].level is Level.BELOW_RECOMMENDED
    assert settings.profile == "STRONG"


def test_the_automatic_check_without_a_gpu_picks_light(registered, monkeypatch):
    bare = replace(weak_machine(), gpus=())
    monkeypatch.setattr(machine, "describe_machine", lambda folder: bare)

    detection.detect_once()

    settings = bpy.context.window_manager.wf_create
    assert settings.profile == "LIGHT"
    assert properties.stored_findings(settings)[0].level is Level.BELOW_MINIMUM


def test_detecting_again_replaces_the_previous_findings(registered, monkeypatch):
    monkeypatch.setattr(machine, "describe_machine", lambda folder: weak_machine())

    detection.check_machine(bpy.context)
    detection.check_machine(bpy.context)

    assert len(bpy.context.window_manager.wf_create.findings) == 5


def test_refresh_engine_stores_the_status_for_the_panel(registered):
    settings = bpy.context.window_manager.wf_create
    settings.engine_status = EngineStatus.INSTALLED.value

    detection.refresh_engine(bpy.context)

    assert settings.engine_status == EngineStatus.NOT_INSTALLED.value
    assert not settings.update_available


def test_the_automatic_check_survives_loading_the_startup_file(registered):
    bpy.ops.wm.read_homefile(use_empty=True)

    assert bpy.app.timers.is_registered(detection.detect_once)


def test_loading_a_file_schedules_the_check_again(registered):
    if bpy.app.timers.is_registered(detection.detect_once):
        bpy.app.timers.unregister(detection.detect_once)

    bpy.ops.wm.read_homefile(use_empty=True)

    assert bpy.app.timers.is_registered(detection.detect_once)
    assert detection.on_file_loaded in bpy.app.handlers.load_post


def test_unregister_removes_the_file_load_hook(registered):
    wf_create.unregister()

    assert detection.on_file_loaded not in bpy.app.handlers.load_post
    wf_create.register()


def test_checking_the_machine_does_not_estimate_the_download_until_asked(registered, monkeypatch):
    monkeypatch.setattr(machine, "describe_machine", lambda folder: weak_machine())
    settings = bpy.context.window_manager.wf_create

    profile = detection.check_machine(bpy.context)

    assert settings.download_gb == 0.0
    detection.estimate_download(bpy.context, profile)
    assert settings.download_gb > 0.0
