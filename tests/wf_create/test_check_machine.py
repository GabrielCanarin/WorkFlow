import bpy
import pytest

import wf_create
from wf_create import properties, state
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


def test_check_machine_stores_findings_and_drives(registered, monkeypatch, tmp_path):
    monkeypatch.setattr(machine, "describe_machine", lambda folder: weak_machine())
    monkeypatch.setattr(machine, "list_drives", lambda: [(tmp_path, 120 * GIB)])

    result = bpy.ops.wf_create.check_machine()

    settings = bpy.context.window_manager.wf_create
    findings = properties.stored_findings(settings)
    assert result == {"FINISHED"}
    assert [finding.item for finding in findings] == ["GPU", "Driver", "RAM", "Disk", "System"]
    assert findings[0].level is Level.BELOW_MINIMUM
    assert findings[2].level is Level.BELOW_RECOMMENDED
    assert findings[4].level is Level.BELOW_RECOMMENDED
    assert settings.detected
    assert [(item.path, item.free_gb) for item in settings.drives] == [(str(tmp_path), 120.0)]


def test_check_machine_replaces_the_previous_findings(registered, monkeypatch):
    monkeypatch.setattr(machine, "describe_machine", lambda folder: weak_machine())
    monkeypatch.setattr(machine, "list_drives", lambda: [])

    bpy.ops.wf_create.check_machine()
    bpy.ops.wf_create.check_machine()

    assert len(bpy.context.window_manager.wf_create.findings) == 5
