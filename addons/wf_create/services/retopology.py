# Reads the mesh to rebuild and puts the finished quads in its place. The engine sees the mesh as
# it stands in the scene, modifiers and scale included, centred and one unit large.
from dataclasses import dataclass

import bpy
import numpy
from mathutils import Matrix, Vector

from ..core import contract
from .importer import ensure_collection
from .mesh_data import triangle_corners, vertex_positions


@dataclass(frozen=True)
class SourceSurface:
    points: numpy.ndarray
    triangles: numpy.ndarray
    # From the engine's space back to the object's own.
    to_local: Matrix


def read_surface(obj: bpy.types.Object, depsgraph: bpy.types.Depsgraph) -> SourceSurface:
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        if not mesh.polygons:
            raise ValueError(f"{obj.name} has no faces.")
        points, triangles = vertex_positions(mesh), triangle_corners(mesh)
    finally:
        evaluated.to_mesh_clear()
    if not obj.matrix_world.determinant():
        raise ValueError(f"{obj.name} has a scale of zero.")
    world = numpy.array(obj.matrix_world)
    points = points.astype(numpy.float64) @ world[:3, :3].T + world[:3, 3]
    low, high = points.min(axis=0), points.max(axis=0)
    centre, size = (low + high) / 2, float((high - low).max())
    if not size:
        raise ValueError(f"{obj.name} has no size, all its points are in one place.")
    to_world = Matrix.Translation(Vector(centre)) @ Matrix.Scale(size, 4)
    return SourceSurface(
        (points - centre) / size, triangles, obj.matrix_world.inverted() @ to_world
    )


def place_quads(
    source: bpy.types.Object,
    points: numpy.ndarray,
    quads: numpy.ndarray,
    to_local: Matrix,
    scene: bpy.types.Scene,
) -> bpy.types.Object:
    _discard_result(source)
    name = f"{source.name} Retopology"
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points, [], quads, shade_flat=False)
    mesh.transform(to_local)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    obj.matrix_world = source.matrix_world
    obj[contract.STAGE_KEY] = contract.RETOPOLOGY_STAGE
    obj.wf_create_retopology.source = source
    source.wf_create_retopology.result = obj
    ensure_collection(scene, contract.RETOPOLOGY_COLLECTION_NAME).objects.link(obj)
    return obj


def _discard_result(source: bpy.types.Object) -> None:
    # A copy of the original carries the same result: only the original's own is replaced.
    result = source.wf_create_retopology.result
    if result is None or result.wf_create_retopology.source != source:
        return
    mesh = result.data
    bpy.data.objects.remove(result)
    if not mesh.users:
        bpy.data.meshes.remove(mesh)
