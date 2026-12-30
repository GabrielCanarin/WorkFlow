# Mends a thin wall that came out of the AI in shreds, so that there is one surface to put quads on.
# Gaps are filled with voxels, the narrow ones first, and only where the filling is a thin plug from
# one side of the wall to the other: folds, sleeves and rims stay open.
import bpy
import numpy

from .polylines import point_tree
from .surface_topology import (
    connected_labels,
    halves,
    neighbour_mean,
    quad_edges,
    quad_vertex_normals,
    triangle_tree,
    unit,
)
from .surface_voxels import grown_and_shrunk, near_places

# A mesh is in shreds with more tunnels than this. A lantern has 33, a boot 14, a torn dress 900.
_TUNNELS = 100
# In quads: half the width of the gaps filled in each round.
_REACHES = (1.2, 2.5, 5.0)
# The voxel, as a share of the reach but never under so many quads.
_VOXEL, _FINEST = 0.2, 0.35
# The skin of a filled gap stays this many voxels out, or a thin plug would be gone.
_SPARE = 0.6
# The thickest plug, in quads and as a share of the reach. A thicker one closes a sleeve.
_WALL, _BULGE = 1.0, 0.4
# In quads: half the width of the grooves filled beside a lace or an engraving, where no quad fits.
# A gap with no bottom this far down goes through, like the one between two legs, and stays, and a
# groove has to be this far from it, or it is only where that gap ends.
_GROOVE, _THROUGH, _KEPT_OPEN = 0.9, 8.0, 1.5
# As a cosine: how far the bottom of a groove may lean.
_BOTTOM = 0.4
_CALM = 3
# In voxels: how much of a groove is there to fill at all, and how far a plug goes past the gap,
# to be one with the wall around it.
_SOME, _OVERLAP = 0.8, 2.5
# In voxels: how far out the look for the wall starts, how far in it ends, and how deep a second
# look starts.
_ABOVE, _BELOW, _INSIDE = 0.9, 1.0, 0.3


def is_shredded(count: int, triangles: numpy.ndarray, edges: numpy.ndarray) -> bool:
    # Of a mesh with so many points.
    used = numpy.zeros(count, dtype=bool)
    used[triangles] = True
    # Each part is known by the smallest of its vertices.
    label = connected_labels(count, edges[:, 0], edges[:, 1])
    parts = int((used & (label == numpy.arange(count))).sum())
    return parts - (int(used.sum()) - len(edges) + len(triangles)) / 2 > _TUNNELS


def sealed(
    points: numpy.ndarray, triangles: numpy.ndarray, quad: float, scene: bpy.types.Scene
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The plugs are closed solids laid over the mesh. The voxels that come next make one of both.
    for reach in _REACHES:
        voxel = quad * max(_VOXEL * reach, _FINEST)
        offsets = (reach * quad, _SPARE * voxel - reach * quad)
        filled, quads = grown_and_shrunk(points, triangles, voxel, offsets, scene)
        if not len(quads):
            break
        filled_triangles = halves(quads)
        plugs = _plugs((points, triangles), (filled, quads), voxel, quad * (_WALL + _BULGE * reach))
        if not plugs.any():
            continue
        patch, sides = near_places(
            filled, filled_triangles, filled[plugs], _OVERLAP * voxel, voxel, scene
        )
        triangles = numpy.concatenate((triangles, halves(sides) + len(points)))
        points = numpy.concatenate((points, patch))
    return points, triangles


def without_grooves(
    points: numpy.ndarray, triangles: numpy.ndarray, quad: float, scene: bpy.types.Scene
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Fills what is too narrow for a quad and has a bottom, and nothing else.
    voxel = _FINEST * quad
    offsets = (_GROOVE * quad, -_GROOVE * quad)
    wall = triangle_tree(points, triangles)
    with wall.beside():
        filled, quads = grown_and_shrunk(points, triangles, voxel, offsets, scene)
    if not len(quads):
        return points, triangles
    ways, edges = -quad_vertex_normals(filled, quads), quad_edges(quads)
    # The lid over a gap is only a few voxels wide, and a small lean would hit the side of it.
    for _ in range(_CALM):
        ways = unit(neighbour_mean(ways, edges))
    start = _ABOVE * voxel
    facing, met, depth = wall.cast(filled - start * ways, ways, start + _THROUGH * quad)
    through = ~met
    # A look that only grazes a side of the gap has not found its bottom.
    leaning = numpy.abs((facing.astype(float) * ways.astype(numpy.float32)).sum(axis=1))
    grooves = met & (depth > start + _SOME * voxel) & (leaning > _BOTTOM)
    if through.any():
        grooves[grooves] = _far_from(filled[grooves], filled[through], _KEPT_OPEN * quad)
    if not grooves.any():
        return points, triangles
    patch, sides = near_places(
        filled, halves(quads), filled[grooves], _OVERLAP * voxel, voxel, scene
    )
    return (
        numpy.concatenate((points, patch)),
        numpy.concatenate((triangles, halves(sides) + len(points))),
    )


def _far_from(places: numpy.ndarray, others: numpy.ndarray, reach: float) -> numpy.ndarray:
    tree = point_tree(others)
    return tree.nearest(places)[1] > reach


def _plugs(
    given: tuple[numpy.ndarray, numpy.ndarray],
    filled: tuple[numpy.ndarray, numpy.ndarray],
    voxel: float,
    thickest: float,
) -> numpy.ndarray:
    # The vertices of the filled surface from where a look inwards leaves on the other side without
    # ever meeting the given one.
    points, quads = filled
    wall, skin = triangle_tree(*given), triangle_tree(points, halves(quads))
    normals = quad_vertex_normals(points, quads)
    above, inside = points + _ABOVE * voxel * normals, points - _INSIDE * voxel * normals
    first = wall.cast(above, -normals, thickest + (_ABOVE + _INSIDE + _BELOW) * voxel)
    _, leaves, out = skin.cast(inside, -normals, thickest)
    # Nothing on the way to where it leaves, nor right behind.
    needed = numpy.maximum((_ABOVE + _BELOW) * voxel, out + (_ABOVE + _INSIDE + _BELOW) * voxel)
    return leaves & ~(first[1] & (first[2] < needed.astype(numpy.float32)))
