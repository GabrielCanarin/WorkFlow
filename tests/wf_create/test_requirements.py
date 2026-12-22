from dataclasses import replace
from pathlib import Path

import pytest

import wf_create
from wf_create.core.install_plan import required_bytes
from wf_create.core.manifest import CORE_TIERS, files_for, load_manifest
from wf_create.core.profiles import Gpu, Profile
from wf_create.core.requirements import Finding, Level, Machine, check, install_allowed

GIB = 1024


def good_machine() -> Machine:
    return Machine(
        gpus=(Gpu("NVIDIA GeForce RTX 4070", 12 * GIB, "581.15"),),
        ram_mib=32 * GIB,
        free_disk_mib=200 * GIB,
        system="Windows",
        release="11",
        is_64bit=True,
    )


def level_of(machine: Machine, item: str) -> Level:
    return next(finding.level for finding in check(machine) if finding.item == item)


def test_check_returns_the_items_in_order():
    items = [finding.item for finding in check(good_machine())]

    assert items == ["GPU", "Driver", "RAM", "Disk", "System"]
    assert all(finding.level is Level.OK for finding in check(good_machine()))


@pytest.mark.parametrize(
    ("change", "item", "expected"),
    [
        ({"gpus": (Gpu("RTX 3070", 8 * GIB, "581.15"),)}, "GPU", Level.BELOW_RECOMMENDED),
        ({"gpus": (Gpu("RTX 3050", 6 * GIB, "581.15"),)}, "GPU", Level.BELOW_MINIMUM),
        ({"gpus": (Gpu("RTX 4070", 12 * GIB, "575.10"),)}, "Driver", Level.BELOW_MINIMUM),
        ({"gpus": (Gpu("RTX 4070", 12 * GIB, "580.00"),)}, "Driver", Level.OK),
        ({"gpus": (Gpu("RTX 4070", 12 * GIB, "N/A"),)}, "Driver", Level.BELOW_MINIMUM),
        ({"ram_mib": 12 * GIB}, "RAM", Level.BELOW_MINIMUM),
        ({"ram_mib": int(15.8 * GIB)}, "RAM", Level.BELOW_RECOMMENDED),
        ({"ram_mib": int(31.8 * GIB)}, "RAM", Level.OK),
        ({"free_disk_mib": 89 * GIB}, "Disk", Level.BELOW_MINIMUM),
        ({"free_disk_mib": 90 * GIB}, "Disk", Level.BELOW_RECOMMENDED),
        ({"free_disk_mib": 100 * GIB}, "Disk", Level.OK),
        ({"system": "Darwin", "release": "25.0"}, "System", Level.BELOW_MINIMUM),
        ({"release": "10"}, "System", Level.BELOW_RECOMMENDED),
        ({"release": "8.1"}, "System", Level.BELOW_MINIMUM),
        ({"is_64bit": False}, "System", Level.BELOW_MINIMUM),
        ({"system": "Linux", "release": "6.8"}, "System", Level.BELOW_MINIMUM),
    ],
)
def test_check_marks_each_item_against_minimum_and_recommended(change, item, expected):
    machine = replace(good_machine(), **change)

    assert level_of(machine, item) is expected


def test_check_without_nvidia_is_below_minimum():
    machine = replace(good_machine(), gpus=())

    findings = {finding.item: finding for finding in check(machine)}

    assert findings["GPU"].level is Level.BELOW_MINIMUM
    assert findings["GPU"].found == "No NVIDIA GPU found"
    assert findings["Driver"].level is Level.BELOW_MINIMUM


def test_check_uses_the_gpu_with_the_most_memory():
    gpus = (Gpu("Small", 4 * GIB, "500.0"), Gpu("Big", 24 * GIB, "581.15"))

    findings = check(replace(good_machine(), gpus=gpus))

    assert findings[0].found == "Big, 24 GB"
    assert findings[1].level is Level.OK


def test_install_allowed_only_when_all_minimums_met_or_warning_accepted():
    ready = check(good_machine())
    low = check(replace(good_machine(), ram_mib=8 * GIB))
    weak = [Finding("RAM", "8 GB", "16 GB", "32 GB", Level.BELOW_RECOMMENDED)]

    assert install_allowed(ready, False)
    assert install_allowed(weak, False)
    assert not install_allowed(low, False)
    assert install_allowed(low, True)


@pytest.mark.parametrize("profile", list(Profile))
def test_check_disk_smaller_than_the_install_is_below_minimum(profile):
    manifest = load_manifest((Path(wf_create.__file__).parent / "engine.toml").read_text())
    needed = required_bytes(files_for(manifest, profile, "windows-x86_64", CORE_TIERS), {})
    machine = replace(good_machine(), free_disk_mib=needed // 1024**2 - 1)

    assert level_of(machine, "Disk") is Level.BELOW_MINIMUM
