# Machine requirements: compare what the machine has with the minimum and recommended values.
from dataclasses import dataclass
from enum import StrEnum

from .profiles import Gpu

_MIB_PER_GB = 1024
_TOLERANCE = 0.95
_GPU_MIN_MIB = 8 * _MIB_PER_GB * _TOLERANCE
_GPU_RECOMMENDED_MIB = 12 * _MIB_PER_GB * _TOLERANCE
_DRIVER_MIN = 580
_RAM_MIN_MIB = 16 * _MIB_PER_GB * _TOLERANCE
_RAM_RECOMMENDED_MIB = 32 * _MIB_PER_GB * _TOLERANCE
_DISK_MIN_MIB = 40 * _MIB_PER_GB
_DISK_RECOMMENDED_MIB = 100 * _MIB_PER_GB


class Level(StrEnum):
    OK = "OK"
    BELOW_RECOMMENDED = "BELOW_RECOMMENDED"
    BELOW_MINIMUM = "BELOW_MINIMUM"


@dataclass(frozen=True)
class Machine:
    gpus: tuple[Gpu, ...]
    ram_mib: int
    free_disk_mib: int
    system: str
    release: str
    is_64bit: bool


@dataclass(frozen=True)
class Finding:
    item: str
    found: str
    minimum: str
    recommended: str
    level: Level


def check(machine: Machine) -> list[Finding]:
    return [
        _check_gpu(machine),
        _check_driver(machine),
        _check_ram(machine),
        _check_disk(machine),
        _check_system(machine),
    ]


def install_allowed(findings: list[Finding], accepted_warning: bool) -> bool:
    return accepted_warning or all(finding.level is not Level.BELOW_MINIMUM for finding in findings)


def _gigabytes(mib: float) -> str:
    return f"{mib / _MIB_PER_GB:.1f}".removesuffix(".0")


def _level(value: float, minimum: float, recommended: float) -> Level:
    if value < minimum:
        return Level.BELOW_MINIMUM
    return Level.BELOW_RECOMMENDED if value < recommended else Level.OK


def _best_gpu(machine: Machine) -> Gpu | None:
    return max(machine.gpus, key=lambda gpu: gpu.vram_mib, default=None)


def _check_gpu(machine: Machine) -> Finding:
    gpu = _best_gpu(machine)
    found = "No NVIDIA GPU found" if gpu is None else f"{gpu.name}, {_gigabytes(gpu.vram_mib)} GB"
    level = (
        Level.BELOW_MINIMUM
        if gpu is None
        else _level(gpu.vram_mib, _GPU_MIN_MIB, _GPU_RECOMMENDED_MIB)
    )
    return Finding("GPU", found, "NVIDIA, 8 GB", "NVIDIA, 12 GB", level)


def _driver_major(driver: str) -> int | None:
    try:
        return int(driver.split(".", maxsplit=1)[0])
    except ValueError:
        return None


def _check_driver(machine: Machine) -> Finding:
    gpu = _best_gpu(machine)
    major = None if gpu is None else _driver_major(gpu.driver)
    found = "Not found" if gpu is None or not gpu.driver else gpu.driver
    level = Level.BELOW_MINIMUM if major is None or major < _DRIVER_MIN else Level.OK
    return Finding("Driver", found, "580 or newer", "580 or newer", level)


def _check_ram(machine: Machine) -> Finding:
    level = _level(machine.ram_mib, _RAM_MIN_MIB, _RAM_RECOMMENDED_MIB)
    return Finding("RAM", f"{_gigabytes(machine.ram_mib)} GB", "16 GB", "32 GB", level)


def _check_disk(machine: Machine) -> Finding:
    level = _level(machine.free_disk_mib, _DISK_MIN_MIB, _DISK_RECOMMENDED_MIB)
    found = f"{_gigabytes(machine.free_disk_mib)} GB free"
    return Finding("Disk", found, "40 GB free", "100 GB free", level)


def _check_system(machine: Machine) -> Finding:
    found = f"{machine.system} {machine.release}".strip()
    if not machine.is_64bit:
        found += " (32-bit)"
    return Finding("System", found, "Windows 10 64-bit", "Windows 11", _system_level(machine))


def _system_level(machine: Machine) -> Level:
    if not machine.is_64bit:
        return Level.BELOW_MINIMUM
    if machine.system == "Linux":
        return Level.BELOW_RECOMMENDED
    if machine.system != "Windows" or machine.release not in {"10", "11"}:
        return Level.BELOW_MINIMUM
    return Level.OK if machine.release == "11" else Level.BELOW_RECOMMENDED
