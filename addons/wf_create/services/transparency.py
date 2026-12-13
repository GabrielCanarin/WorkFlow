# Reads whether the input image of a run already has transparency. The file header settles JPEGs
# and opaque PNGs; only images that may hold alpha are loaded, and only RGBA ones decoded.
from pathlib import Path

import bpy
import numpy

from ..core.sources import cannot_be_transparent

_THRESHOLD = 0.5
_CHANNELS = 4
_HEAD_BYTES = 64 * 1024
# Bits per pixel Blender reports for RGB buffers of 8, 16 and 32 bits per channel.
_RGB_DEPTHS = frozenset({24, 48, 96})


def has_transparency(path: Path) -> bool:
    with path.open("rb") as file:
        head = file.read(_HEAD_BYTES)
    if cannot_be_transparent(head):
        return False
    # A private copy: an image the user already loaded from this file stays untouched.
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        if image.depth in _RGB_DEPTHS:
            return False
        width, height = image.size
        pixels = numpy.empty(width * height * _CHANNELS, dtype=numpy.float32)
        image.pixels.foreach_get(pixels)
    finally:
        bpy.data.images.remove(image)
    return bool((pixels[3::_CHANNELS] < _THRESHOLD).any())
