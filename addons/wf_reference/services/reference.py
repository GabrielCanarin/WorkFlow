# Creates the reference empty from an image using only the data API, never bpy.context or bpy.ops.
from pathlib import Path

import bpy

from ..core import contract
from ..core.framing import PixelSize, Placement


def load_image(path: Path) -> bpy.types.Image:
    return bpy.data.images.load(str(path), check_existing=True)


def pixel_size(image: bpy.types.Image) -> PixelSize:
    width, height = image.size
    return PixelSize(width=width, height=height)


def ensure_collection(scene: bpy.types.Scene, name: str) -> bpy.types.Collection:
    collection = bpy.data.collections.get(name)
    if collection is None:
        collection = bpy.data.collections.new(name)
    if collection.name not in scene.collection.children:
        scene.collection.children.link(collection)
    return collection


def create_reference(
    name: str,
    image: bpy.types.Image,
    placement: Placement,
    opacity: float,
    collection: bpy.types.Collection,
) -> bpy.types.Object:
    reference = bpy.data.objects.new(name, None)
    reference.empty_display_type = "IMAGE"
    reference.data = image
    reference.empty_display_size = placement.display_size
    reference.location = placement.location
    reference.rotation_euler = placement.rotation
    reference.use_empty_image_alpha = opacity < 1.0
    reference.color[3] = opacity
    reference.hide_render = True
    reference[contract.STAGE_KEY] = contract.STAGE
    reference[contract.SOURCE_IMAGE_KEY] = image.filepath
    collection.objects.link(reference)
    return reference
