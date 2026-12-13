# Names and visibility of the mesh versions generated from one image ("Shark v1", "Shark v2").
import re
from pathlib import PurePosixPath

MAX_BASE_LENGTH = 48
DEFAULT_BASE = "Model"
_SEPARATORS = re.compile(r"[\\/]")
_WORD_BREAKS = re.compile(r"[\s_-]+")


def next_version(existing: list[int]) -> int:
    return max(existing, default=0) + 1


def version_name(base: str, version: int) -> str:
    if version <= 0:
        raise ValueError(f"Version must be positive, got {version}.")
    return f"{base} v{version}"


def base_name(image_path: str) -> str:
    # Paths may come from Windows or be Blender relative ("//"), so split on both separators.
    file_name = _SEPARATORS.split(image_path)[-1]
    words = _WORD_BREAKS.split(PurePosixPath(file_name).stem) if file_name else []
    title = " ".join(word.capitalize() for word in words if word)
    return title[:MAX_BASE_LENGTH].rstrip() or DEFAULT_BASE


def visible_versions(chosen: int, all_versions: list[int]) -> dict[int, bool]:
    shown = chosen if chosen in all_versions else max(all_versions, default=None)
    return {version: version == shown for version in all_versions}
