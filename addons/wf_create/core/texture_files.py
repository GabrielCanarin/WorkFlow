# Where a mesh's texture files go and what they are called: textures/<object>/T_<object>_<Map>.png
# beside the .blend, following the usual engine naming. A name that had to be changed to be path
# safe gets a short hash of the real name, so two objects never share files.
import hashlib
import re
from pathlib import Path

from .texture_graph import MapKind

TEXTURE_DIRECTORY = "textures"
_FALLBACK = "Model"
_MAX_LENGTH = 40
_RESERVED = frozenset(
    {"CON", "PRN", "AUX", "NUL"} | {f"{port}{n}" for port in ("COM", "LPT") for n in range(1, 10)}
)
_UNSAFE = re.compile(r"[^A-Za-z0-9-]+")
_SUFFIXES = {
    MapKind.COLOR: "BaseColor",
    MapKind.METAL: "Metallic",
    MapKind.ROUGHNESS: "Roughness",
    MapKind.AO: "AO",
    MapKind.NORMAL: "Normal",
}


def safe_name(object_name: str) -> str:
    safe = _UNSAFE.sub("_", object_name).strip("_")[:_MAX_LENGTH].strip("_")
    if safe and safe == object_name and safe.upper() not in _RESERVED:
        return safe
    digest = hashlib.sha1(object_name.encode("utf-8")).hexdigest()[:6]
    return f"{safe or _FALLBACK}_{digest}"


def map_prefix(folder_name: str) -> str:
    return f"T_{folder_name}_"


def map_file_name(object_name: str, kind: MapKind) -> str:
    return f"{map_prefix(safe_name(object_name))}{_SUFFIXES[kind]}.png"


def texture_folder(blend_path: str, object_name: str) -> Path | None:
    if not blend_path:
        return None
    return Path(blend_path).parent / TEXTURE_DIRECTORY / safe_name(object_name)


def material_name(object_name: str) -> str:
    return f"M_{object_name}"
