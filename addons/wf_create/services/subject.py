# Measures the subject in the full-size mask the engine saved: how many rows it spans.
from pathlib import Path

import bpy
import numpy

_THRESHOLD = 0.5
_CHANNELS = 4


def subject_rows(path: Path) -> tuple[int, int]:
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        width, height = image.size
        pixels = numpy.empty(width * height * _CHANNELS, dtype=numpy.float32)
        image.pixels.foreach_get(pixels)
    finally:
        bpy.data.images.remove(image)
    red = pixels.reshape(height, width, _CHANNELS)[:, :, 0]
    rows = numpy.flatnonzero((red > _THRESHOLD).any(axis=1))
    if rows.size == 0:
        raise ValueError(f"The subject mask is empty: {path}.")
    return int(rows[-1] - rows[0]) + 1, height
