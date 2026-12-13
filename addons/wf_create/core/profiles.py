# GPU profiles: pick Light, Standard or Strong from the VRAM nvidia-smi reports.
from dataclasses import dataclass
from enum import StrEnum

_MIB_PER_GB = 1024
_TOLERANCE = 0.95
_STANDARD_MIN_MIB = 10 * _MIB_PER_GB * _TOLERANCE
_STRONG_MIN_MIB = 16 * _MIB_PER_GB * _TOLERANCE


class Profile(StrEnum):
    LIGHT = "LIGHT"
    STANDARD = "STANDARD"
    STRONG = "STRONG"


@dataclass(frozen=True)
class Gpu:
    name: str
    vram_mib: int
    driver: str


def parse_nvidia_smi(text: str) -> list[Gpu]:
    gpus: list[Gpu] = []
    for line in text.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 3 or not parts[0] or not parts[2]:
            continue
        try:
            vram_mib = int(parts[1])
        except ValueError:
            continue
        gpus.append(Gpu(parts[0], vram_mib, parts[2]))
    return gpus


def pick_profile(gpus: list[Gpu]) -> Profile:
    if not gpus:
        return Profile.LIGHT
    return _profile_for(max(gpu.vram_mib for gpu in gpus))


def _profile_for(vram_mib: int) -> Profile:
    if vram_mib >= _STRONG_MIN_MIB:
        return Profile.STRONG
    if vram_mib >= _STANDARD_MIN_MIB:
        return Profile.STANDARD
    return Profile.LIGHT
