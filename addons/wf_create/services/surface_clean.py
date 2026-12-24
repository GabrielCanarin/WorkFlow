# Closes the tears of a mesh with voxels, so that the quads run over them, and pulls every other
# place back to where it was, so that no detail is lost.
import bpy
import numpy
from mathutils.bvhtree import BVHTree

from .mesh_data import fill_triangles, vertex_positions
from .surface_topology import (
    connected_labels,
    counted_edges,
    neighbour_mean,
    quad_edges,
    quad_vertex_normals,
    triangle_tree,
)

# In quads: the voxel, and half the width of the widest gap to close.
_VOXEL, _REACH = 0.22, 0.45
# With longer borders than this it is a sheet, which has no inside to fill with voxels.
_OPEN = 8.0
# In voxels. Cloth thinner than a voxel would be gone, so the skin stays this far out until it is
# pulled back.
_SPARE = 0.6
_BAND = 4
# A place goes back to the original only where both face the same way: over a tear they do not.
_SAME_SIDE = 0.6
_UNSURE = 0.3
_BLUR = 3
# A part with fewer faces than this is dust.
_DUST = 200


def cleaned(
    points: numpy.ndarray, triangles: numpy.ndarray, quad: float, scene: bpy.types.Scene
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # `quad` is the side of the quads to come.
    if _open_length(points, triangles) > _OPEN * quad:
        return points, triangles
    voxel, reach = _VOXEL * quad, _REACH * quad
    skin, quads = _skin(points, triangles, voxel, reach, scene)
    if not len(quads):
        return points, triangles
    edges = quad_edges(quads)
    skin = _pulled_back(skin, quads, edges, triangle_tree(points, triangles), quad)
    skin, quads = _without_dust(skin, quads, edges)
    return skin, numpy.concatenate((quads[:, :3], quads[:, [0, 2, 3]]))


def _open_length(points: numpy.ndarray, triangles: numpy.ndarray) -> float:
    pairs, uses = counted_edges(triangles)
    ends = points[pairs[uses == 1]]
    return float(numpy.linalg.norm(ends[:, 0] - ends[:, 1], axis=1).sum())


def _skin(
    points: numpy.ndarray,
    triangles: numpy.ndarray,
    voxel: float,
    reach: float,
    scene: bpy.types.Scene,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Grown and shrunk again: what grew together stays together.
    mesh = bpy.data.meshes.new("surface")
    obj = bpy.data.objects.new("surface", mesh)
    nodes = bpy.data.node_groups.new("surface", "GeometryNodeTree")
    scene.collection.objects.link(obj)
    try:
        fill_triangles(mesh, points, triangles)
        _wire(nodes, voxel, (reach, _SPARE * voxel - reach))
        obj.modifiers.new("skin", "NODES").node_group = nodes
        layer = scene.view_layers[0]
        layer.update()
        skin = obj.evaluated_get(layer.depsgraph).data
        corners = numpy.empty(len(skin.loops), dtype=numpy.int32)
        skin.loops.foreach_get("vertex_index", corners)
        return vertex_positions(skin), corners.reshape(-1, 4).astype(numpy.int64)
    finally:
        bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(mesh)
        bpy.data.node_groups.remove(nodes)


def _wire(tree: bpy.types.NodeTree, voxel: float, offsets: tuple[float, ...]) -> None:
    for side in ("INPUT", "OUTPUT"):
        tree.interface.new_socket("Mesh", in_out=side, socket_type="NodeSocketGeometry")
    grid = tree.nodes.new("GeometryNodeMeshToSDFGrid")
    grid.inputs["Voxel Size"].default_value = voxel
    grid.inputs["Band Width"].default_value = _BAND
    tree.links.new(tree.nodes.new("NodeGroupInput").outputs[0], grid.inputs["Mesh"])
    for offset in offsets:
        moved = tree.nodes.new("GeometryNodeSDFGridOffset")
        moved.inputs["Distance"].default_value = offset
        tree.links.new(grid.outputs[0], moved.inputs["Grid"])
        grid = moved
    skin = tree.nodes.new("GeometryNodeGridToMesh")
    skin.inputs["Threshold"].default_value = 0.0
    tree.links.new(grid.outputs[0], skin.inputs["Grid"])
    tree.links.new(skin.outputs[0], tree.nodes.new("NodeGroupOutput").inputs[0])


def _pulled_back(
    points: numpy.ndarray,
    quads: numpy.ndarray,
    edges: numpy.ndarray,
    original: BVHTree,
    quad: float,
) -> numpy.ndarray:
    normals, spare = quad_vertex_normals(points, quads), _SPARE * _VOXEL * quad
    hits = [original.find_nearest(place)[:2] for place in points.tolist()]
    places = numpy.array([place[:] for place, _ in hits])
    facing = numpy.array([normal[:] for _, normal in hits])
    shift = places - points
    sure = (facing * normals).sum(axis=1) > _SAME_SIDE
    sure &= numpy.linalg.norm(shift, axis=1) < _REACH * quad + spare
    # Over a tear the skin only gives back what it was kept out, eased into what is around it.
    shift = numpy.where(sure[:, None], shift, -spare * normals)
    weight = numpy.where(sure, 1.0, _UNSURE)[:, None]
    for _ in range(_BLUR):
        around = neighbour_mean(numpy.column_stack((shift * weight, weight)), edges)
        total = 2 * around + numpy.column_stack((shift * weight, weight))
        shift, weight = total[:, :3] / total[:, 3:], total[:, 3:] / 3
    moved = points + shift
    away = -(((moved - places) * facing).sum(axis=1) * sure)[:, None] * facing
    return moved + (away + neighbour_mean(away, edges)) / 2


def _without_dust(
    points: numpy.ndarray, quads: numpy.ndarray, edges: numpy.ndarray
) -> tuple[numpy.ndarray, numpy.ndarray]:
    part = connected_labels(len(points), edges[:, 0], edges[:, 1])[quads[:, 0]]
    faces = numpy.bincount(part)
    kept = quads[faces[part] >= min(_DUST, faces.max())]
    used, renamed = numpy.unique(kept, return_inverse=True)
    return points[used], renamed.reshape(-1, 4)
