# Machine description: RAM, free disk, system and GPUs, plus the drives to choose a folder from.
import ctypes
import os
import platform
import shutil
import sys
from pathlib import Path

from ..core.requirements import Machine
from . import gpu

_MIB = 1024**2
_WINDOWS_11_BUILD = 22000


def nearest_existing(path: Path) -> Path:
    while not path.exists() and path.parent != path:
        path = path.parent
    return path


def describe_machine(folder: Path) -> Machine:
    system, release = os_release()
    free = shutil.disk_usage(nearest_existing(folder)).free
    return Machine(
        gpus=tuple(gpu.query_gpus()),
        ram_mib=_ram_mib(),
        free_disk_mib=free // _MIB,
        system=system,
        release=release,
        is_64bit=platform.machine().lower() in {"amd64", "x86_64", "arm64", "aarch64"},
    )


def os_release() -> tuple[str, str]:
    system = platform.system()
    release = platform.release()
    # platform.release() keeps reporting "10" on Windows 11; the build number tells them apart.
    if system == "Windows" and release == "10" and _windows_build() >= _WINDOWS_11_BUILD:
        release = "11"
    return system, release


def _windows_build() -> int:
    return sys.getwindowsversion().build  # type: ignore[attr-defined]


def list_drives() -> list[tuple[Path, int]]:
    roots = _windows_roots() if os.name == "nt" else _posix_roots()
    drives: list[tuple[Path, int]] = []
    for root in roots:
        try:
            drives.append((root, shutil.disk_usage(root).free // _MIB))
        except OSError:
            continue
    return drives


def _windows_roots() -> list[Path]:
    letters = (f"{letter}:\\" for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    return [Path(root) for root in letters if Path(root).exists()]


def _posix_roots() -> list[Path]:
    roots = [Path("/")]
    home = Path.home()
    if home.exists() and home.stat().st_dev != roots[0].stat().st_dev:
        roots.append(home)
    return roots


def _ram_mib() -> int:
    if os.name == "nt":
        return _windows_ram_bytes() // _MIB
    return _linux_ram_kib() // 1024


def _linux_ram_kib() -> int:
    try:
        lines = Path("/proc/meminfo").read_text(encoding="utf-8").splitlines()
    except OSError:
        return 0
    for line in lines:
        if line.startswith("MemTotal:"):
            return int(line.split()[1])
    return 0


class _MemoryStatus(ctypes.Structure):
    _fields_ = (
        ("length", ctypes.c_ulong),
        ("memory_load", ctypes.c_ulong),
        ("total_physical", ctypes.c_ulonglong),
        ("available_physical", ctypes.c_ulonglong),
        ("total_page_file", ctypes.c_ulonglong),
        ("available_page_file", ctypes.c_ulonglong),
        ("total_virtual", ctypes.c_ulonglong),
        ("available_virtual", ctypes.c_ulonglong),
        ("available_extended_virtual", ctypes.c_ulonglong),
    )


def _windows_ram_bytes() -> int:
    status = _MemoryStatus()
    status.length = ctypes.sizeof(_MemoryStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))  # type: ignore[attr-defined]
    return status.total_physical
