# Turns the objects the glTF importer created into one version of a 3D card: a single mesh joined
# with bmesh, scaled to the subject height, standing on the ground, marked with the contract.
from dataclasses import dataclass
from pathlib import Path

import bmesh
import bpy
import numpy
from mathutils import Matrix, Vector

from ..core import contract
from ..core.scale import mesh_scale
from ..core.versions import base_name, next_version, version_name, visible_versions


@dataclass(frozen=True)
class VersionPlacement:
    source_image: Path
    height: float
    location: tuple[float, float, float]


def ensure_collection(scene: bpy.types.Scene, name: str) -> bpy.types.Collection:
    collection = bpy.data.collections.get(name)
    if collection is None:
        collection = bpy.data.collections.new(name)
    if collection.name not in scene.collection.children:
        scene.collection.children.link(collection)
    return collection


def place_version(
    objects: list[bpy.types.Object],
    node: bpy.types.Node,
    scene: bpy.types.Scene,
    placement: VersionPlacement,
) -> bpy.types.Object:
    try:
        meshes = [obj for obj in objects if obj.type == "MESH"]
        if not meshes:
            raise ValueError("The engine's mesh file has no mesh in it.")
        mesh = _joined_mesh(meshes)
    finally:
        discard_imported(objects)
    try:
        _stand_on_ground(mesh, placement.height)
    except ValueError:
        bpy.data.meshes.remove(mesh)
        raise

    version = next_version([entry.version for entry in node.versions])
    name = version_name(base_name(str(placement.source_image)), version)
    mesh.name = name
    obj = bpy.data.objects.new(name, mesh)
    obj.location = placement.location
    obj[contract.STAGE_KEY] = contract.STAGE
    obj[contract.SOURCE_IMAGE_KEY] = str(placement.source_image)
    obj[contract.VERSION_KEY] = version
    obj[contract.CARD_KEY] = node.name
    ensure_collection(scene, contract.COLLECTION_NAME).objects.link(obj)

    entry = node.versions.add()
    entry.version = version
    entry.object = obj
    show_version(node, version)
    return obj


def show_version(node: bpy.types.Node, version: int) -> None:
    numbers = [entry.version for entry in node.versions]
    if version not in numbers:
        raise ValueError(f"The card has no version {version}.")
    node.chosen = version
    visible = visible_versions(version, numbers)
    for entry in node.versions:
        if entry.object is None:
            continue
        hidden = not visible[entry.version]
        entry.object.hide_viewport = hidden
        entry.object.hide_render = hidden


def discard_imported(objects: list[bpy.types.Object]) -> None:
    # Only for objects the importer just created: their data goes too once nothing else uses it.
    data = [obj.data for obj in objects if obj.data is not None]
    for obj in objects:
        bpy.data.objects.remove(obj)
    for datablock in data:
        if datablock.users == 0 and isinstance(datablock, bpy.types.Mesh):
            bpy.data.meshes.remove(datablock)


def discard_collections(collections: list[bpy.types.Collection]) -> None:
    for collection in collections:
        bpy.data.collections.remove(collection)


def _joined_mesh(meshes: list[bpy.types.Object]) -> bpy.types.Mesh:
    materials: list[bpy.types.Material | None] = []
    material_indices: list[numpy.ndarray] = []
    target = bpy.data.meshes.new("version")
    bm = bmesh.new()
    try:
        for obj in meshes:
            # A copy, so a mesh shared by several imported objects is moved once per object.
            copy = obj.data.copy()
            try:
                copy.transform(obj.matrix_world)
                material_indices.append(_remapped_materials(copy, materials))
                bm.from_mesh(copy)
            finally:
                bpy.data.meshes.remove(copy)
        bm.to_mesh(target)
    finally:
        bm.free()
    for material in materials:
        target.materials.append(material)
    if materials:
        target.polygons.foreach_set("material_index", numpy.concatenate(material_indices))
    target.update()
    return target


def _remapped_materials(
    mesh: bpy.types.Mesh, materials: list[bpy.types.Material | None]
) -> numpy.ndarray:
    indices = numpy.zeros(len(mesh.polygons), dtype=numpy.int32)
    if not mesh.materials:
        return indices
    mesh.polygons.foreach_get("material_index", indices)
    remap = []
    for material in mesh.materials:
        if material not in materials:
            materials.append(material)
        remap.append(materials.index(material))
    return numpy.asarray(remap, dtype=numpy.int32)[numpy.clip(indices, 0, len(remap) - 1)]


def _stand_on_ground(mesh: bpy.types.Mesh, height: float) -> None:
    positions = numpy.empty(len(mesh.vertices) * 3, dtype=numpy.float64)
    mesh.vertices.foreach_get("co", positions)
    if positions.size == 0:
        raise ValueError("The engine's mesh has no vertices.")
    points = positions.reshape(-1, 3)
    low, high = points.min(axis=0), points.max(axis=0)
    factor = mesh_scale(float(high[2] - low[2]), height)
    bottom_center = Vector(((low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]))
    mesh.transform(Matrix.Scale(factor, 4) @ Matrix.Translation(-bottom_center))
    mesh.update()
