# Machine detection lives on the WindowManager so it is never saved into the .blend file.
from pathlib import Path

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    PointerProperty,
    StringProperty,
)

from .core.profiles import Profile
from .core.requirements import Finding, Level

_MIB_PER_GB = 1024


class WF_CREATE_PG_finding(bpy.types.PropertyGroup):
    item: StringProperty(name="Item")
    found: StringProperty(name="Found")
    minimum: StringProperty(name="Minimum")
    recommended: StringProperty(name="Recommended")
    level: StringProperty(name="Level", default=Level.OK.value)


class WF_CREATE_PG_drive(bpy.types.PropertyGroup):
    path: StringProperty(name="Drive")
    free_gb: FloatProperty(name="Free", unit="NONE")


class WF_CREATE_PG_settings(bpy.types.PropertyGroup):
    profile: EnumProperty(
        name="Profile",
        description="Model profile chosen for this machine",
        items=tuple((profile.value, profile.value.capitalize(), "") for profile in Profile),
        default=Profile.LIGHT.value,
    )
    profile_reason: StringProperty(
        name="Reason",
        description="Why this profile was chosen",
        default="",
    )
    gpu_found: BoolProperty(
        name="NVIDIA GPU Found",
        description="Whether nvidia-smi reported a GPU the last time it was checked",
        default=False,
    )
    disk_needed_gb: FloatProperty(
        name="Disk Needed",
        description="Disk space the install needs for this profile, in GB",
        default=0.0,
        min=0.0,
        unit="NONE",
    )
    findings: CollectionProperty(type=WF_CREATE_PG_finding)
    drives: CollectionProperty(type=WF_CREATE_PG_drive)
    accept_below_minimum: BoolProperty(
        name="I understand it may not work",
        description="Install even though this machine is below the minimum requirements",
        default=False,
    )
    detected: BoolProperty(
        name="Detected",
        description="Whether the GPU was checked in this session",
        default=False,
    )


def store_findings(settings: bpy.types.PropertyGroup, findings: list[Finding]) -> None:
    settings.findings.clear()
    for finding in findings:
        entry = settings.findings.add()
        entry.item = finding.item
        entry.found = finding.found
        entry.minimum = finding.minimum
        entry.recommended = finding.recommended
        entry.level = finding.level.value


def stored_findings(settings: bpy.types.PropertyGroup) -> list[Finding]:
    return [
        Finding(entry.item, entry.found, entry.minimum, entry.recommended, Level(entry.level))
        for entry in settings.findings
    ]


def store_drives(settings: bpy.types.PropertyGroup, drives: list[tuple[Path, int]]) -> None:
    settings.drives.clear()
    for path, free_mib in drives:
        entry = settings.drives.add()
        entry.path = str(path)
        entry.free_gb = free_mib / _MIB_PER_GB


classes = (WF_CREATE_PG_finding, WF_CREATE_PG_drive, WF_CREATE_PG_settings)
_register_classes, _unregister_classes = bpy.utils.register_classes_factory(classes)


def register() -> None:
    _register_classes()
    bpy.types.WindowManager.wf_create = PointerProperty(type=WF_CREATE_PG_settings)


def unregister() -> None:
    del bpy.types.WindowManager.wf_create
    _unregister_classes()
