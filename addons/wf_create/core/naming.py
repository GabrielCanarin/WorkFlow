# Name of a generated mesh, taken from its source image ("great_white-shark.png" -> "Great White
# Shark"). Repeats are left to Blender, which adds its own ".001" suffix.
import re
from pathlib import PurePosixPath

MAX_BASE_LENGTH = 48
DEFAULT_BASE = "Model"
_SEPARATORS = re.compile(r"[\\/]")
_WORD_BREAKS = re.compile(r"[\s_-]+")
# ComfyUI numbers what it saves ("hat_00001_.png"); the counter is not part of the name.
_ENGINE_COUNTER = re.compile(r"_\d{5}_$")


def base_name(image_path: str) -> str:
    # Paths may come from Windows or be Blender relative ("//"), so split on both separators.
    file_name = _SEPARATORS.split(image_path)[-1]
    stem = _ENGINE_COUNTER.sub("", PurePosixPath(file_name).stem) if file_name else ""
    words = _WORD_BREAKS.split(stem)
    title = " ".join(word.capitalize() for word in words if word)
    return title[:MAX_BASE_LENGTH].rstrip() or DEFAULT_BASE
