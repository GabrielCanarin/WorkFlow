# Reads whether the input image of a run already has transparency.
from pathlib import Path

import bpy
import numpy

_THRESHOLD = 0.5
_CHANNELS = 4


def has_transparency(path: Path) -> bool:
    pixels = _pixels(path)
    return bool((pixels[:, :, 3] < _THRESHOLD).any())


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
