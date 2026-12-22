# Gets a mesh ready for the retopology engine: split vertices welded, triangles without area gone
# and, on a dense mesh, only as many triangles as the engine makes use of.
import bpy
import numpy

from .mesh_data import triangle_corners, vertex_positions

# Vertices closer than this share of the mesh's size are the same one, split along a seam.
_WELD = 1e-7


def prepare_surface(
    points: numpy.ndarray, triangles: numpy.ndarray, limit: int, scene: bpy.types.Scene
) -> tuple[numpy.ndarray, numpy.ndarray]:
    points, triangles = _welded(points, triangles)
    if not len(triangles):
        raise ValueError("The mesh has no surface, only loose points or lines.")
    if len(triangles) <= limit:
        return points, triangles
    return _decimated(points, triangles, limit / len(triangles), scene)


def _welded(points: numpy.ndarray, triangles: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    low = points.min(axis=0)
    step = max(float((points.max(axis=0) - low).max()), 1e-30) * _WELD
    cells = numpy.round((points - low) / step).astype(numpy.int64)
    _, first, same = numpy.unique(cells, axis=0, return_index=True, return_inverse=True)
    triangles = same.reshape(-1)[triangles]
    a, b, c = triangles.T
    return points[first], triangles[(a != b) & (b != c) & (c != a)]


def _decimated(
    points: numpy.ndarray, triangles: numpy.ndarray, ratio: float, scene: bpy.types.Scene
) -> tuple[numpy.ndarray, numpy.ndarray]:
    mesh = bpy.data.meshes.new("surface")
    obj = bpy.data.objects.new("surface", mesh)
    scene.collection.objects.link(obj)
    try:
        mesh.from_pydata(points, [], triangles)
        modifier = obj.modifiers.new("decimate", "DECIMATE")
        modifier.ratio = ratio
        modifier.use_collapse_triangulate = True
        layer = scene.view_layers[0]
        layer.update()
        reduced = obj.evaluated_get(layer.depsgraph).data
        return vertex_positions(reduced), triangle_corners(reduced)
    finally:
        bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(mesh)
