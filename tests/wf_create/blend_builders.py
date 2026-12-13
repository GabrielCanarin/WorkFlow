# Files and scene objects the wf_create Blender tests generate inside tmp_path.
from collections.abc import Iterable
from pathlib import Path

import bpy


def save_image(
    path: Path,
    width: int,
    height: int,
    white_rows: Iterable[int] = range(0),
    background_alpha: float | None = None,
) -> Path:
    # white_rows count from the top of the picture, as an image viewer shows it. A background
    # alpha saves an RGBA file whose other pixels have that alpha; without it the file is RGB.
    alpha = background_alpha is not None
    image = bpy.data.images.new(path.stem, width, height, alpha=alpha)
    pixels = [0.0, 0.0, 0.0, background_alpha if alpha else 1.0] * (width * height)
    for row in white_rows:
        bottom_up = height - 1 - row
        start = bottom_up * width * 4
        pixels[start : start + width * 4] = [1.0, 1.0, 1.0, 1.0] * width
    image.pixels.foreach_set(pixels)
    image.filepath_raw = str(path)
    image.file_format = "PNG"
    image.save()
    bpy.data.images.remove(image)
    return path


def export_glb(path: Path, boxes: list[tuple[float, float, float]], parent: bool = False) -> Path:
    # Builds unit-sized boxes (2 m tall) at the given centers in a scratch scene and exports them.
    scene = bpy.data.scenes.new("glb export")
    root = None
    if parent:
        root = bpy.data.objects.new("glb root", None)
        scene.collection.objects.link(root)
    for index, center in enumerate(boxes):
        mesh = bpy.data.meshes.new(f"box {index}")
        vertices, faces = _box(center)
        mesh.from_pydata(vertices, [], faces)
        box = bpy.data.objects.new(f"box {index}", mesh)
        box.parent = root
        scene.collection.objects.link(box)
    with bpy.context.temp_override(scene=scene):
        bpy.ops.export_scene.gltf(filepath=str(path), use_active_scene=True)
    for obj in list(scene.objects):
        data = obj.data
        bpy.data.objects.remove(obj)
        if data is not None:
            bpy.data.meshes.remove(data)
    bpy.data.scenes.remove(scene)
    return path


def _box(center: tuple[float, float, float]) -> tuple[list, list]:
    x, y, z = center
    vertices = [
        (x + dx, y + dy, z + dz) for dx in (-0.5, 0.5) for dy in (-0.5, 0.5) for dz in (-1.0, 1.0)
    ]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return vertices, faces


def stage_one_reference(path: Path, display_size: float) -> bpy.types.Object:
    reference = bpy.data.objects.new("REF_shark", None)
    reference.empty_display_type = "IMAGE"
    reference.data = bpy.data.images.load(str(path))
    reference.empty_display_size = display_size
    reference["wf_stage"] = "reference"
    bpy.context.scene.collection.objects.link(reference)
    return reference
