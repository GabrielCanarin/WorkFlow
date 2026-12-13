# Reads the images of a run: whether the input already has transparency, and how many rows the
# subject spans in the full-size mask the engine saved.
from pathlib import Path

import bpy
import numpy

_THRESHOLD = 0.5
_CHANNELS = 4


def has_transparency(path: Path) -> bool:
    pixels = _pixels(path)
    return bool((pixels[:, :, 3] < _THRESHOLD).any())


def subject_rows(path: Path) -> tuple[int, int]:
    pixels = _pixels(path)
    red = pixels[:, :, 0]
    rows = numpy.flatnonzero((red > _THRESHOLD).any(axis=1))
    if rows.size == 0:
        raise ValueError(f"The subject mask is empty: {path}.")
    return int(rows[-1] - rows[0]) + 1, pixels.shape[0]


def _pixels(path: Path) -> numpy.ndarray:
    # A private copy: an image the user already loaded from this file stays untouched.
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        width, height = image.size
        pixels = numpy.empty(width * height * _CHANNELS, dtype=numpy.float32)
        image.pixels.foreach_get(pixels)
    finally:
        bpy.data.images.remove(image)
    return pixels.reshape(height, width, _CHANNELS)
