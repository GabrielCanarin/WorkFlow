# Fast reads of mesh data through foreach_get, shared by the services that need vertex positions.
import bpy
import numpy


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
