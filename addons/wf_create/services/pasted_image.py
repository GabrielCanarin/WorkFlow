# Writes an image pasted from the clipboard to a PNG outside the .blend, then drops the datablock,
# so the Image card points to a stable file and the .blend does not grow.
from pathlib import Path

import bpy


def save_pasted_image(image: bpy.types.Image, path: Path) -> Path:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        image.filepath_raw = str(path)
        image.file_format = "PNG"
        image.save()
    finally:
        bpy.data.images.remove(image)
    return path
