# Where a mesh's texture files go and what they are called: textures/<object>/T_<object>_<Map>.png
# beside the .blend, following the usual engine naming.
import re
from pathlib import Path

from .texture_graph import MapKind

TEXTURE_DIRECTORY = "textures"
_FALLBACK = "Model"
_UNSAFE = re.compile(r"[^A-Za-z0-9-]+")
_SUFFIXES = {
    MapKind.COLOR: "BaseColor",
    MapKind.METAL: "Metallic",
    MapKind.ROUGHNESS: "Roughness",
    MapKind.AO: "AO",
}


def safe_name(object_name: str) -> str:
    return _UNSAFE.sub("_", object_name).strip("_") or _FALLBACK


def map_file_name(object_name: str, kind: MapKind) -> str:
    return f"T_{safe_name(object_name)}_{_SUFFIXES[kind]}.png"


def texture_folder(blend_path: str, object_name: str) -> Path | None:
    if not blend_path:
        return None
    return Path(blend_path).parent / TEXTURE_DIRECTORY / safe_name(object_name)


def material_name(object_name: str) -> str:
    return f"M_{object_name}"
