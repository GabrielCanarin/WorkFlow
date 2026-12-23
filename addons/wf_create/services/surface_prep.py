# Gets a mesh ready for the retopology engine: split vertices welded, triangles without area gone,
# only as many triangles as asked for, the surface repaired and the tears closed.
import bpy
import numpy

from .mesh_data import triangle_corners, vertex_positions
from .surface_repair import repaired
from .surface_tears import close_tears

# Vertices closer than this share of the mesh's size are the same one, split along a seam.
_WELD = 1e-7
# In quads: the outline of a triangle nobody will miss and the distance between searches for holes.
_EXPENDABLE, _HOLE_SEARCH = 8.0, 0.5


def prepare_surface(  # noqa: PLR0913 - the mesh and how much of it to keep
    points: numpy.ndarray,
    triangles: numpy.ndarray,
    quad: float,
    scene: bpy.types.Scene,
    *,
    limit: int,
    largest_hole: float,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # At most `limit` triangles. `quad` is the side of one, and the way around the largest hole to
    # close is in those.
    points, triangles = reduced(points, triangles, limit, scene)
    points, triangles = repaired(points, triangles, _EXPENDABLE * quad)
    if not largest_hole:
        return points, triangles
    return close_tears(points, triangles, largest_hole * quad, _HOLE_SEARCH * quad)


def reduced(
    points: numpy.ndarray, triangles: numpy.ndarray, limit: int, scene: bpy.types.Scene
) -> tuple[numpy.ndarray, numpy.ndarray]:
    points, triangles = _welded(points, triangles)
    if not len(triangles):
        raise ValueError("The mesh has no surface, only loose points or lines.")
    if len(triangles) > limit:
        points, triangles = _decimated(points, triangles, limit / len(triangles), scene)
    return points, triangles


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
