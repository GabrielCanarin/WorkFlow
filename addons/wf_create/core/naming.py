# Name of a generated mesh, taken from its source image ("great_white-shark.png" -> "Great White
# Shark"). Repeats are left to Blender, which adds its own ".001" suffix.
import re
from pathlib import PurePosixPath

MAX_BASE_LENGTH = 48
DEFAULT_BASE = "Model"
_SEPARATORS = re.compile(r"[\\/]")
_WORD_BREAKS = re.compile(r"[\s_-]+")


def base_name(image_path: str) -> str:
    # Paths may come from Windows or be Blender relative ("//"), so split on both separators.
    file_name = _SEPARATORS.split(image_path)[-1]
    words = _WORD_BREAKS.split(PurePosixPath(file_name).stem) if file_name else []
    title = " ".join(word.capitalize() for word in words if word)
    return title[:MAX_BASE_LENGTH].rstrip() or DEFAULT_BASE
