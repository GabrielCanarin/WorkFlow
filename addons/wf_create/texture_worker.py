# Copies the maps of a high poly to its low poly, run by a second Blender in the background so the
# user's own never freezes. Baking and unwrapping exist only as operators. Arguments: the file with
# both meshes and the size of the maps, which go beside it.
import importlib
import sys
from pathlib import Path
from types import ModuleType

import bpy
import numpy

ADDON = Path(__file__).resolve().parent
_SAMPLES = 4
# How far the low poly may be from the high one: more than nearly all of it is, and in shares of
# the size of the mesh never less nor more than this.
_MOST, _ROOM = 99.5, 3.0
_NEAREST, _FARTHEST = 0.002, 0.03
# In shares of the map: the colour that goes on past each piece, and the gap between two pieces.
_MARGIN, _GAP = 1 / 256, 1 / 256
# A piece of the map ends where the surface turns more than this, in radians.
_FLAT = 1.15


def _texture() -> ModuleType:
    # The add-on is a package inside a folder this Blender knows nothing about.
    if str(ADDON.parent) not in sys.path:
        sys.path.append(str(ADDON.parent))
    return importlib.import_module(f"{ADDON.name}.services.texture")


def copy(blend: str, size: int) -> None:
    texture = _texture()
    with bpy.data.libraries.load(str(Path(blend).resolve())) as (given, wanted):
        wanted.objects = given.objects
    pair = {obj.get(texture.ROLE_KEY): obj for obj in wanted.objects}
    high, low = pair[texture.HIGH], pair[texture.LOW]
    scene = bpy.context.scene
    for obj in list(scene.collection.all_objects):
        bpy.data.objects.remove(obj)
    for obj in (high, low):
        scene.collection.objects.link(obj)
        obj.select_set(True)
    bpy.context.view_layer.objects.active = low
    if not low.data.uv_layers:
        high.select_set(False)
        numpy.save("places.npy", _unwrapped(low))
        high.select_set(True)

    maps = texture.earlier_maps(high, frozenset())
    _set_up(scene, _reach(high, low), size)
    source, target = _painted_material(high), _empty_material(low)
    for kind, image in maps.items():
        source.image = image
        target.image = _new_map(kind, size, kind in texture.NON_COLOR)
        bpy.ops.object.bake(type="EMIT")
        target.image.save()
    target.image = _new_map("NORMAL", size, True)
    bpy.ops.object.bake(type="NORMAL")
    target.image.save()


def _unwrapped(low: bpy.types.Object) -> numpy.ndarray:
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=_FLAT, island_margin=_GAP)
    bpy.ops.object.mode_set(mode="OBJECT")
    layer = low.data.uv_layers.active
    places = numpy.empty(len(low.data.loops) * 2, dtype=numpy.float32)
    layer.uv.foreach_get("vector", places)
    return places.reshape(-1, 2)


def _reach(high: bpy.types.Object, low: bpy.types.Object) -> float:
    # The middle of a face is where it is farthest from what it was laid on.
    bpy.context.view_layer.update()
    away = [
        (high.closest_point_on_mesh(face.center)[1] - face.center).length
        for face in low.data.polygons
    ]
    size = max(high.dimensions)
    return float(
        numpy.clip(_ROOM * numpy.percentile(away, _MOST), _NEAREST * size, _FARTHEST * size)
    )


def _set_up(scene: bpy.types.Scene, reach: float, size: int) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.samples = _SAMPLES
    bake = scene.render.bake
    bake.use_selected_to_active = True
    bake.cage_extrusion = reach
    bake.max_ray_distance = 2 * reach
    bake.margin = round(size * _MARGIN)


def _painted_material(high: bpy.types.Object) -> bpy.types.Node:
    # Gives off the colours of a map as they are, with no light on them.
    material, picture = _material(high)
    nodes, links = material.node_tree.nodes, material.node_tree.links
    glow, output = nodes.new("ShaderNodeEmission"), nodes.new("ShaderNodeOutputMaterial")
    links.new(picture.outputs["Color"], glow.inputs["Color"])
    links.new(glow.outputs["Emission"], output.inputs["Surface"])
    return picture


def _empty_material(low: bpy.types.Object) -> bpy.types.Node:
    material, picture = _material(low)
    # Blender bakes into the picture of the active node.
    material.node_tree.nodes.active = picture
    return picture


def _material(obj: bpy.types.Object) -> tuple[bpy.types.Material, bpy.types.Node]:
    material = bpy.data.materials.new(obj.name)
    material.node_tree.nodes.clear()
    obj.data.materials.clear()
    obj.data.materials.append(material)
    return material, material.node_tree.nodes.new("ShaderNodeTexImage")


def _new_map(kind: str, size: int, is_data: bool) -> bpy.types.Image:
    image = bpy.data.images.new(kind, size, size, is_data=is_data)
    image.filepath_raw = str(Path(f"{kind}.png").resolve())
    image.file_format = "PNG"
    return image


if __name__ == "__main__":
    blend_file, map_size = sys.argv[sys.argv.index("--") + 1 :]
    copy(blend_file, int(map_size))
