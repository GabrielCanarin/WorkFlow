# Turns the objects the glTF importer created into one new mesh object of a 3D card: copied, or
# joined with bmesh when there are several, scaled to the card height, standing on the ground and
# marked with the contract. Earlier meshes are left alone; the user manages them in the outliner.
from dataclasses import dataclass
from pathlib import Path

import bmesh
import bpy
import numpy
from mathutils import Matrix, Vector

from ..core import contract
from ..core.naming import base_name
from ..core.scale import mesh_scale


@dataclass(frozen=True)
class MeshPlacement:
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


def place_mesh(
    objects: list[bpy.types.Object],
    node: bpy.types.Node,
    scene: bpy.types.Scene,
    placement: MeshPlacement,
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

    name = base_name(str(placement.source_image))
    mesh.name = name
    obj = bpy.data.objects.new(name, mesh)
    obj.location = placement.location
    obj[contract.STAGE_KEY] = contract.STAGE
    obj[contract.SOURCE_IMAGE_KEY] = str(placement.source_image)
    obj[contract.CARD_KEY] = node.name
    ensure_collection(scene, contract.COLLECTION_NAME).objects.link(obj)
    return obj


def discard_imported(objects: list[bpy.types.Object]) -> None:
    # Only for objects the importer just created: their meshes go too once nothing else uses them.
    # A set, since glTF instancing lets several objects share one mesh.
    meshes = {obj.data for obj in objects if isinstance(obj.data, bpy.types.Mesh)}
    for obj in objects:
        bpy.data.objects.remove(obj)
    for mesh in meshes:
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)


def discard_collections(collections: list[bpy.types.Collection]) -> None:
    for collection in collections:
        bpy.data.collections.remove(collection)


def _joined_mesh(meshes: list[bpy.types.Object]) -> bpy.types.Mesh:
    # The engine saves one mesh, so the usual case is a plain copy; bmesh only joins several.
    if len(meshes) == 1:
        return _world_copy(meshes[0])
    materials: list[bpy.types.Material | None] = []
    material_indices: list[numpy.ndarray] = []
    target = bpy.data.meshes.new("generated")
    bm = bmesh.new()
    try:
        for obj in meshes:
            copy = _world_copy(obj)
            try:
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
    return target


def _world_copy(obj: bpy.types.Object) -> bpy.types.Mesh:
    # A copy, so a mesh shared by several imported objects is moved once per object.
    copy = obj.data.copy()
    copy.transform(obj.matrix_world)
    return copy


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
    positions = numpy.empty(len(mesh.vertices) * 3, dtype=numpy.float32)
    mesh.vertices.foreach_get("co", positions)
    if positions.size == 0:
        raise ValueError("The engine's mesh has no vertices.")
    points = positions.reshape(-1, 3)
    low, high = points.min(axis=0).astype(float), points.max(axis=0).astype(float)
    factor = mesh_scale(high[2] - low[2], height)
    bottom_center = Vector(((low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]))
    mesh.transform(Matrix.Scale(factor, 4) @ Matrix.Translation(-bottom_center))
    mesh.update()
