# Turns a mesh into voxels and back: with the library of solid.py, or with Geometry Nodes on a mesh
# of its own that is gone after.
from collections.abc import Callable, Sequence

import bpy
import numpy

from . import solid
from .mesh_data import fill_triangles, vertex_positions

_BAND = 4
# In voxels: a longer move is made in steps, because the voxels only know what is near the surface.
_STEP = 2.0

# Adds its nodes to the tree and gives the socket of the grid it ends with. It takes the socket of
# the mesh.
Build = Callable[[bpy.types.NodeTree, bpy.types.NodeSocket], bpy.types.NodeSocket]


def grown_and_shrunk(
    points: numpy.ndarray,
    triangles: numpy.ndarray,
    voxel: float,
    offsets: Sequence[float],
    scene: bpy.types.Scene,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The quads of the surface after it moves out by each of the offsets, or in where negative.
    moves = []
    for offset in offsets:
        steps = max(1, int(numpy.ceil(abs(offset) / (_STEP * voxel) - 1e-6)))
        moves += [offset / steps] * steps
    if solid.LIBRARY:
        made = solid.moved(points, triangles, voxel, _BAND, moves)
        if made is not None:
            return made

    def build(tree: bpy.types.NodeTree, mesh: bpy.types.NodeSocket) -> bpy.types.NodeSocket:
        grid = _grid(tree, mesh, voxel)
        for move in moves:
            moved = tree.nodes.new("GeometryNodeSDFGridOffset")
            moved.inputs["Distance"].default_value = move
            tree.links.new(grid, moved.inputs["Grid"])
            grid = moved.outputs[0]
        return grid

    return _made(points, triangles, build, scene)


def near_places(  # noqa: PLR0913, PLR0917 - the surface, the balls around the places and the scene
    points: numpy.ndarray,
    triangles: numpy.ndarray,
    places: numpy.ndarray,
    reach: float,
    voxel: float,
    scene: bpy.types.Scene,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The part of the solid that is this close to one of the places, closed where it was cut.
    if solid.LIBRARY:
        made = solid.near(points, triangles, places, reach, voxel, _BAND)
        if made is not None:
            return made
    mesh = bpy.data.meshes.new("places")
    held = bpy.data.objects.new("places", mesh)

    def build(tree: bpy.types.NodeTree, solid: bpy.types.NodeSocket) -> bpy.types.NodeSocket:
        given = tree.nodes.new("GeometryNodeObjectInfo")
        given.inputs["Object"].default_value = held
        dots = tree.nodes.new("GeometryNodeMeshToPoints")
        tree.links.new(given.outputs["Geometry"], dots.inputs["Mesh"])
        balls = tree.nodes.new("GeometryNodePointsToSDFGrid")
        balls.inputs["Radius"].default_value = reach
        balls.inputs["Voxel Size"].default_value = voxel
        tree.links.new(dots.outputs[0], balls.inputs["Points"])
        both = tree.nodes.new("GeometryNodeSDFGridBoolean")
        both.operation = "INTERSECT"
        # Some versions of Blender have one socket for every grid.
        grids = [socket for socket in both.inputs if socket.enabled]
        tree.links.new(_grid(tree, solid, voxel), grids[0])
        tree.links.new(balls.outputs[0], grids[-1])
        return both.outputs[0]

    try:
        mesh.vertices.add(len(places))
        mesh.vertices.foreach_set("co", places.astype(numpy.float32).ravel())
        scene.collection.objects.link(held)
        return _made(points, triangles, build, scene)
    finally:
        bpy.data.objects.remove(held)
        bpy.data.meshes.remove(mesh)


def _grid(
    tree: bpy.types.NodeTree, mesh: bpy.types.NodeSocket, voxel: float
) -> bpy.types.NodeSocket:
    grid = tree.nodes.new("GeometryNodeMeshToSDFGrid")
    grid.inputs["Voxel Size"].default_value = voxel
    grid.inputs["Band Width"].default_value = _BAND
    tree.links.new(mesh, grid.inputs["Mesh"])
    return grid.outputs[0]


def _made(
    points: numpy.ndarray, triangles: numpy.ndarray, build: Build, scene: bpy.types.Scene
) -> tuple[numpy.ndarray, numpy.ndarray]:
    mesh = bpy.data.meshes.new("surface")
    obj = bpy.data.objects.new("surface", mesh)
    tree = bpy.data.node_groups.new("surface", "GeometryNodeTree")
    try:
        scene.collection.objects.link(obj)
        fill_triangles(mesh, points, triangles)
        for side in ("INPUT", "OUTPUT"):
            tree.interface.new_socket("Mesh", in_out=side, socket_type="NodeSocketGeometry")
        grid = build(tree, tree.nodes.new("NodeGroupInput").outputs[0])
        skin = tree.nodes.new("GeometryNodeGridToMesh")
        skin.inputs["Threshold"].default_value = 0.0
        tree.links.new(grid, skin.inputs["Grid"])
        tree.links.new(skin.outputs[0], tree.nodes.new("NodeGroupOutput").inputs[0])
        obj.modifiers.new("skin", "NODES").node_group = tree
        layer = scene.view_layers[0]
        layer.update()
        made = obj.evaluated_get(layer.depsgraph).data
        corners = numpy.empty(len(made.loops), dtype=numpy.int32)
        made.loops.foreach_get("vertex_index", corners)
        return vertex_positions(made), corners.reshape(-1, 4).astype(numpy.int64)
    finally:
        bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(mesh)
        bpy.data.node_groups.remove(tree)
