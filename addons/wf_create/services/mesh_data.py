# Fast reads of mesh data through foreach_get, shared by the services that need vertex positions.
import bpy
import numpy
from mathutils.bvhtree import BVHTree

# Faces measured by away_share: enough to see a plate over 1% of a mesh in about a second.
_SAMPLED_FACES = 40_000


def vertex_positions(mesh: bpy.types.Mesh) -> numpy.ndarray:
    positions = numpy.empty(len(mesh.vertices) * 3, dtype=numpy.float32)
    mesh.vertices.foreach_get("co", positions)
    return positions.reshape(-1, 3)


def tunnels(meshes: list[bpy.types.Mesh]) -> int:
    # Holes through the surface (the genus), from the Euler characteristic V - E + F of the
    # welded meshes: each separate closed piece adds 2 and each tunnel through it takes 2 away.
    # Welding first, since the glTF importer splits vertices along seams. About 4 s for 4M faces.
    total = 0
    for mesh in meshes:
        if not mesh.polygons:
            continue
        welded = _welded(mesh)
        vertices = int(welded.max()) + 1
        first, second = _edges(mesh, welded, vertices)
        characteristic = vertices - len(first) + len(mesh.polygons)
        pieces = _pieces(vertices, first, second)
        total += max(0, (2 * pieces - characteristic) // 2)
    return total


def away_share(
    objects: list[bpy.types.Object], base: list[bpy.types.Object], distance: float
) -> float:
    # The share of the objects' surface farther from the base's surface than distance times the
    # base's size, read at the centers of evenly spread faces, each weighed by its area.
    positions, triangles = _world_triangles(base)
    centers, areas = _sampled_faces(objects)
    if not len(triangles) or not areas.sum():
        return 0.0
    tree = BVHTree.FromPolygons(positions.tolist(), triangles.tolist(), all_triangles=True)
    reach = distance * float((positions.max(axis=0) - positions.min(axis=0)).max())
    far = numpy.array([tree.find_nearest(center, reach)[0] is None for center in centers.tolist()])
    return float(areas[far].sum() / areas.sum())


def _world_triangles(objects: list[bpy.types.Object]) -> tuple[numpy.ndarray, numpy.ndarray]:
    positions, triangles, offset = [], [], 0
    for obj in objects:
        mesh = obj.data
        mesh.calc_loop_triangles()
        corners = numpy.empty(len(mesh.loop_triangles) * 3, dtype=numpy.int32)
        mesh.loop_triangles.foreach_get("vertices", corners)
        positions.append(_in_world(obj, vertex_positions(mesh)))
        triangles.append(corners.reshape(-1, 3).astype(numpy.int64) + offset)
        offset += len(mesh.vertices)
    if not positions:
        return numpy.empty((0, 3)), numpy.empty((0, 3), dtype=numpy.int64)
    return numpy.concatenate(positions), numpy.concatenate(triangles)


def _sampled_faces(objects: list[bpy.types.Object]) -> tuple[numpy.ndarray, numpy.ndarray]:
    total = sum(len(obj.data.polygons) for obj in objects)
    step = max(1, total // _SAMPLED_FACES)
    centers, areas = [], []
    for obj in objects:
        polygons = obj.data.polygons
        middle = numpy.empty(len(polygons) * 3, dtype=numpy.float32)
        polygons.foreach_get("center", middle)
        area = numpy.empty(len(polygons), dtype=numpy.float32)
        polygons.foreach_get("area", area)
        centers.append(_in_world(obj, middle.reshape(-1, 3)[::step]))
        areas.append(area[::step])
    if not centers:
        return numpy.empty((0, 3)), numpy.empty(0)
    return numpy.concatenate(centers), numpy.concatenate(areas)


def _in_world(obj: bpy.types.Object, positions: numpy.ndarray) -> numpy.ndarray:
    matrix = numpy.array(obj.matrix_world, dtype=numpy.float64)
    return positions.astype(numpy.float64) @ matrix[:3, :3].T + matrix[:3, 3]


_GRID = 2**21 - 1


def _welded(mesh: bpy.types.Mesh) -> numpy.ndarray:
    # One integer key per position on a fine grid over the mesh's box, so welding is a 1D unique.
    positions = vertex_positions(mesh).astype(numpy.float64)
    low = positions.min(axis=0)
    span = max(float((positions.max(axis=0) - low).max()), 1e-9)
    cells = numpy.round((positions - low) / span * _GRID).astype(numpy.int64)
    keys = (cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2]
    return numpy.unique(keys, return_inverse=True)[1].reshape(-1)


def _edges(
    mesh: bpy.types.Mesh, welded: numpy.ndarray, vertices: int
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Blender keeps these as int32; a matching buffer lets foreach_get copy instead of convert.
    loops = numpy.empty(len(mesh.loops), dtype=numpy.int32)
    mesh.loops.foreach_get("vertex_index", loops)
    starts = numpy.empty(len(mesh.polygons), dtype=numpy.int32)
    totals = numpy.empty(len(mesh.polygons), dtype=numpy.int32)
    mesh.polygons.foreach_get("loop_start", starts)
    mesh.polygons.foreach_get("loop_total", totals)
    following = numpy.arange(1, len(loops) + 1)
    following[starts + totals - 1] = starts
    ends = welded[loops].astype(numpy.int64)
    low = numpy.minimum(ends, ends[following])
    high = numpy.maximum(ends, ends[following])
    keys = numpy.unique(low * vertices + high)
    return keys // vertices, keys % vertices


def _pieces(vertices: int, first: numpy.ndarray, second: numpy.ndarray) -> int:
    # Connected pieces: each edge hooks the larger root under the smaller, then every vertex
    # jumps to its root; a few rounds settle even millions of faces.
    parent = numpy.arange(vertices)
    while True:
        left, right = parent[first], parent[second]
        apart = left != right
        if not apart.any():
            return int(numpy.count_nonzero(parent == numpy.arange(vertices)))
        numpy.minimum.at(
            parent, numpy.maximum(left, right)[apart], numpy.minimum(left, right)[apart]
        )
        while True:
            jumped = parent[parent]
            if numpy.array_equal(jumped, parent):
                break
            parent = jumped
