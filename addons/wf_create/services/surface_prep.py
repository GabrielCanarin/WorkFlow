# Gets a mesh ready for the retopology engine: split vertices welded, triangles without area gone,
# only as many triangles as asked for, the surface repaired and the tears closed.
import bpy
import numpy

from . import solid
from .mesh_data import fill_triangles, triangle_corners, vertex_positions
from .surface_repair import repaired
from .surface_tears import close_openings, close_tears
from .surface_topology import in_one_place, surface_edges

# A copy with so many triangles is enough to compare the sides of a mesh and to count its bends.
PLAIN_COPY = 24_000
# Vertices closer than this share of the mesh's size are the same one, split along a seam.
_WELD = 1e-7
# The loop around the largest tear to close and the distance between searches, in quads.
_TEAR, _TEAR_SEARCH = 8.0, 0.5


def prepare_surface(
    points: numpy.ndarray,
    triangles: numpy.ndarray,
    quad: float,
    scene: bpy.types.Scene,
    *,
    limit: int,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # At most `limit` triangles. `quad` is the side of the quads to come.
    points, triangles = reduced(points, triangles, limit, scene)
    points, triangles = repaired(points, triangles, _TEAR * quad)
    return _without_tears(*without_openings(points, triangles, quad), quad)


def prepare_part(
    points: numpy.ndarray,
    triangles: numpy.ndarray,
    quad: float,
    scene: bpy.types.Scene,
    *,
    limit: int,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Of a mesh that was cut, where a small opening may be the end of a finger and stays. Those that
    # are made here are closed.
    own = points[numpy.unique(surface_edges(triangles).border)]
    points, triangles = reduced(points, triangles, limit, scene)
    points, triangles = repaired(points, triangles, _TEAR * quad)
    return _without_tears(*close_openings(points, triangles, _TEAR * quad, own), quad)


def without_openings(
    points: numpy.ndarray, triangles: numpy.ndarray, quad: float
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Without the ones too small for a ring of quads.
    return close_openings(points, triangles, _TEAR * quad)


def _without_tears(
    points: numpy.ndarray, triangles: numpy.ndarray, quad: float
) -> tuple[numpy.ndarray, numpy.ndarray]:
    return close_tears(points, triangles, _TEAR * quad, _TEAR_SEARCH * quad)


def reduced(
    points: numpy.ndarray, triangles: numpy.ndarray, limit: int, scene: bpy.types.Scene
) -> tuple[numpy.ndarray, numpy.ndarray]:
    if not numpy.isfinite(points).all():
        raise ValueError("Some points of the mesh have no place. Delete them and try again.")
    points, triangles = _welded(points, triangles)
    if not len(triangles):
        raise ValueError("The mesh has no surface, only loose points or lines.")
    if len(triangles) > limit:
        points, triangles = _decimated(points, triangles, limit / len(triangles), scene)
    return points, triangles


def _welded(points: numpy.ndarray, triangles: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    first, same = in_one_place(points, _WELD)
    triangles = same[triangles]
    a, b, c = triangles.T
    return points[first], triangles[(a != b) & (b != c) & (c != a)]


def _decimated(
    points: numpy.ndarray, triangles: numpy.ndarray, ratio: float, scene: bpy.types.Scene
) -> tuple[numpy.ndarray, numpy.ndarray]:
    if solid.LIBRARY:
        return solid.decimated(points, triangles, ratio)
    mesh = bpy.data.meshes.new("surface")
    obj = bpy.data.objects.new("surface", mesh)
    scene.collection.objects.link(obj)
    try:
        fill_triangles(mesh, points, triangles)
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
