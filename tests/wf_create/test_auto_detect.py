import threading
import time
from dataclasses import replace

import bpy

import wf_create
from wf_create import detection, properties
from wf_create.core.install_plan import EngineStatus
from wf_create.core.profiles import Gpu
from wf_create.core.requirements import Level, Machine
from wf_create.runtime import discover, machine

GIB = 1024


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


def finish_check() -> None:
    while (delay := detection.publish_check()) is not None:
        time.sleep(delay / 20)


def test_the_automatic_check_stores_findings_and_profile(registered, monkeypatch):
    strong = replace(weak_machine(), gpus=(Gpu("RTX 4090", 24576, "581.15"),))
    monkeypatch.setattr(machine, "describe_machine", lambda folder: strong)
    settings = bpy.context.window_manager.wf_create

    again = detection.detect_once()
    finish_check()

    findings = properties.stored_findings(settings)
    assert again is None
    assert settings.detected
    assert [finding.item for finding in findings] == ["GPU", "Driver", "RAM", "Disk", "System"]
    assert findings[2].level is Level.BELOW_RECOMMENDED
    assert settings.profile == "STRONG"
    assert settings.download_gb > 0.0


def test_the_automatic_check_without_a_gpu_picks_light(registered, monkeypatch):
    bare = replace(weak_machine(), gpus=())
    monkeypatch.setattr(machine, "describe_machine", lambda folder: bare)

    detection.detect_once()
    finish_check()

    settings = bpy.context.window_manager.wf_create
    assert settings.profile == "LIGHT"
    assert properties.stored_findings(settings)[0].level is Level.BELOW_MINIMUM


def test_the_machine_check_runs_off_the_main_thread_and_waits_for_the_poll_to_publish(
    registered, monkeypatch
):
    threads: list[threading.Thread] = []

    def describe(folder):
        threads.append(threading.current_thread())
        return weak_machine()

    monkeypatch.setattr(machine, "describe_machine", describe)
    settings = bpy.context.window_manager.wf_create
    settings.detected = False
    settings.findings.clear()

    detection.detect_once()
    detection._check.thread.join(5)

    assert threads == [detection._check.thread]
    assert threads[0] is not threading.main_thread()
    assert not settings.detected
    assert len(settings.findings) == 0
    finish_check()
    assert settings.detected


def test_the_machine_check_walks_the_model_folders_off_the_main_thread(registered, monkeypatch):
    walkers: list[threading.Thread] = []

    def likely(roots, wanted):
        walkers.append(threading.current_thread())
        return set()

    monkeypatch.setattr(machine, "describe_machine", lambda folder: weak_machine())
    monkeypatch.setattr(discover, "likely_present", likely)

    detection.detect_once()
    finish_check()

    assert len(walkers) == 1
    assert walkers[0] is not threading.main_thread()


def test_starting_the_check_twice_runs_one_machine_check(registered, monkeypatch):
    release = threading.Event()
    calls: list[int] = []

    def describe(folder):
        calls.append(1)
        release.wait(5)
        return weak_machine()

    monkeypatch.setattr(machine, "describe_machine", describe)

    detection.detect_once()
    detection.detect_once()
    release.set()
    finish_check()

    assert len(calls) == 1


def test_the_publish_timer_is_persistent_and_survives_loading_a_file(registered, monkeypatch):
    release = threading.Event()

    def describe(folder):
        release.wait(5)
        return weak_machine()

    monkeypatch.setattr(machine, "describe_machine", describe)
    detection.detect_once()

    bpy.ops.wm.read_homefile(use_empty=True)
    release.set()

    assert bpy.app.timers.is_registered(detection.publish_check)
    finish_check()
    assert bpy.context.window_manager.wf_create.detected


def test_unregister_removes_the_publish_timer_and_stops_waiting_for_the_check(
    registered, monkeypatch
):
    release = threading.Event()

    def describe(folder):
        release.wait(5)
        return weak_machine()

    monkeypatch.setattr(machine, "describe_machine", describe)
    detection.detect_once()
    release.set()

    wf_create.unregister()

    assert not bpy.app.timers.is_registered(detection.publish_check)
    assert detection._check is None
    wf_create.register()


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


def test_checking_the_machine_for_the_preflight_does_not_estimate_the_download(
    registered, monkeypatch
):
    monkeypatch.setattr(machine, "describe_machine", lambda folder: weak_machine())
    settings = bpy.context.window_manager.wf_create

    detection.check_machine(bpy.context)

    assert settings.download_gb == 0.0
    assert settings.detected
