# Fast reads of mesh data through foreach_get, shared by the services that need vertex positions.
import bmesh
import bpy
import numpy
from mathutils.bvhtree import BVHTree

# Faces measured by away_share: enough to see a plate over 1% of a mesh in about a second.
_SAMPLED_FACES = 40_000


def vertex_positions(mesh: bpy.types.Mesh) -> numpy.ndarray:
    positions = numpy.empty(len(mesh.vertices) * 3, dtype=numpy.float32)
    mesh.vertices.foreach_get("co", positions)
    return positions.reshape(-1, 3)


def fill_triangles(mesh: bpy.types.Mesh, points: numpy.ndarray, triangles: numpy.ndarray) -> None:
    # What from_pydata does, in a third of the time on a million of them.
    mesh.vertices.add(len(points))
    mesh.vertices.foreach_set("co", points.astype(numpy.float32).ravel())
    mesh.loops.add(triangles.size)
    mesh.loops.foreach_set("vertex_index", triangles.astype(numpy.int32).ravel())
    mesh.polygons.add(len(triangles))
    mesh.polygons.foreach_set("loop_start", numpy.arange(0, triangles.size, 3, dtype=numpy.int32))
    mesh.update(calc_edges=True)


def vertex_normals(mesh: bpy.types.Mesh) -> numpy.ndarray:
    normals = numpy.empty(len(mesh.vertices) * 3, dtype=numpy.float32)
    mesh.vertex_normals.foreach_get("vector", normals)
    return normals.reshape(-1, 3)


def triangle_corners(mesh: bpy.types.Mesh) -> numpy.ndarray:
    mesh.calc_loop_triangles()
    corners = numpy.empty(len(mesh.loop_triangles) * 3, dtype=numpy.int32)
    mesh.loop_triangles.foreach_get("vertices", corners)
    return corners.reshape(-1, 3)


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
    centers, areas = _sampled_faces(objects)
    surface = _surface(base, distance)
    if surface is None or not areas.sum():
        return 0.0
    tree, reach = surface
    far = numpy.array([tree.find_nearest(center, reach)[0] is None for center in centers.tolist()])
    return float(areas[far].sum() / areas.sum())


def patch(objects: list[bpy.types.Object], base: list[bpy.types.Object], distance: float) -> None:
    # Swaps what the objects laid away from the base for the base itself. Their faces farther from
    # the base's surface than distance times its size go, with the faces joined to them farther
    # than a third of it, so the rim where such a plate met the real surface goes too; then the
    # base's faces fill wherever what stays leaves the base's surface bare.
    surface = _surface(base, distance)
    if surface is None or not objects:
        return
    tree, reach = surface
    doomed = [_doomed(obj, tree, reach) for obj in objects]
    filling = _filling(objects, doomed, base, reach / 3)
    for index, (obj, faces) in enumerate(zip(objects, doomed, strict=True)):
        _rebuilt(obj, faces, filling if index == 0 else None)


def _doomed(obj: bpy.types.Object, tree: BVHTree, reach: float) -> numpy.ndarray:
    mesh = obj.data
    middle = numpy.empty(len(mesh.polygons) * 3, dtype=numpy.float32)
    mesh.polygons.foreach_get("center", middle)
    centers = _in_world(obj, middle.reshape(-1, 3)).tolist()
    nearest = [tree.find_nearest(center, reach)[3] for center in centers]
    gaps = numpy.array([reach if gap is None else gap for gap in nearest])
    return _grown(mesh, gaps >= reach, gaps > reach / 3)


def _filling(
    objects: list[bpy.types.Object],
    doomed: list[numpy.ndarray],
    base: list[bpy.types.Object],
    reach: float,
) -> tuple[numpy.ndarray, numpy.ndarray] | None:
    # The base's triangles, in world space, whose middle has no face that stays within reach or
    # that have a bare corner, and those within half of reach around them, so the filling tucks
    # under the edge of what stays instead of leaving a slit along it.
    positions, triangles = _world_triangles(objects, doomed)
    base_positions, base_triangles = _world_triangles(base)
    if not len(base_triangles):
        return None
    centers = base_positions[base_triangles].mean(axis=1)
    if len(triangles):
        tree = BVHTree.FromPolygons(positions.tolist(), triangles.tolist(), all_triangles=True)
        far = [tree.find_nearest(center, reach)[0] is None for center in centers.tolist()]
        normals = _vertex_normals(base_positions, base_triangles)
        bare = _bare(tree, base_positions, normals, reach)
        missing = numpy.array(far, dtype=bool) | bare[base_triangles].any(axis=1)
    else:
        missing = numpy.ones(len(base_triangles), dtype=bool)
    if not missing.any():
        return None
    missing |= _around(base_positions, base_triangles[missing], centers, reach / 2)
    used, corners = numpy.unique(base_triangles[missing], return_inverse=True)
    return base_positions[used], corners.reshape(-1, 3)


def _bare(
    tree: BVHTree, points: numpy.ndarray, normals: numpy.ndarray, reach: float
) -> numpy.ndarray:
    # Points no face touches, nor crosses within reach straight over or under them: past a torn
    # edge, or beside a deep fold, the nearest face is close but off to the side.
    touch = reach / 100
    starts = points - normals * reach
    bare = numpy.zeros(len(points), dtype=bool)
    for index, (point, start, normal) in enumerate(
        zip(points.tolist(), starts.tolist(), normals.tolist(), strict=True)
    ):
        if tree.find_nearest(point, touch)[0] is None:
            bare[index] = tree.ray_cast(start, normal, 2 * reach)[0] is None
    return bare


def _vertex_normals(positions: numpy.ndarray, triangles: numpy.ndarray) -> numpy.ndarray:
    # Each vertex's normal: the sum of its triangles' normals, which weighs them by their area.
    corners = positions[triangles]
    faces = numpy.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    owners = triangles.reshape(-1)
    normals = numpy.stack(
        [
            numpy.bincount(owners, numpy.repeat(faces[:, axis], 3), len(positions))
            for axis in range(3)
        ],
        axis=1,
    )
    return normals / numpy.maximum(numpy.linalg.norm(normals, axis=1), 1e-30)[:, None]


def _around(
    positions: numpy.ndarray, triangles: numpy.ndarray, points: numpy.ndarray, distance: float
) -> numpy.ndarray:
    # Which points lie within distance of the triangles.
    tree = BVHTree.FromPolygons(positions.tolist(), triangles.tolist(), all_triangles=True)
    return numpy.array(
        [tree.find_nearest(point, distance)[0] is not None for point in points.tolist()]
    )


def _rebuilt(
    obj: bpy.types.Object,
    doomed: numpy.ndarray,
    filling: tuple[numpy.ndarray, numpy.ndarray] | None,
) -> None:
    if not doomed.any() and filling is None:
        return
    mesh = obj.data
    edited = bmesh.new()
    edited.from_mesh(mesh)
    edited.faces.ensure_lookup_table()
    faces = [edited.faces[index] for index in numpy.flatnonzero(doomed).tolist()]
    bmesh.ops.delete(edited, geom=faces, context="FACES")
    if filling is not None:
        positions, triangles = filling
        inverse = numpy.linalg.inv(numpy.array(obj.matrix_world, dtype=numpy.float64))
        local = positions @ inverse[:3, :3].T + inverse[:3, 3]
        piece = bpy.data.meshes.new("filling")
        piece.from_pydata(local.tolist(), [], triangles.tolist(), shade_flat=False)
        edited.from_mesh(piece)
        bpy.data.meshes.remove(piece)
    edited.to_mesh(mesh)
    edited.free()


def _surface(objects: list[bpy.types.Object], distance: float) -> tuple[BVHTree, float] | None:
    # A tree of the objects' surface and distance times their size; None when they have none.
    positions, triangles = _world_triangles(objects)
    if not len(triangles):
        return None
    tree = BVHTree.FromPolygons(positions.tolist(), triangles.tolist(), all_triangles=True)
    return tree, distance * float((positions.max(axis=0) - positions.min(axis=0)).max())


def _grown(mesh: bpy.types.Mesh, seeds: numpy.ndarray, open_to: numpy.ndarray) -> numpy.ndarray:
    # The seed faces and every face open_to allows that reaches them through shared corners.
    if not seeds.any():
        return seeds
    corners = _welded(mesh)
    loops = numpy.empty(len(mesh.loops), dtype=numpy.int32)
    mesh.loops.foreach_get("vertex_index", loops)
    starts = numpy.empty(len(mesh.polygons), dtype=numpy.int32)
    mesh.polygons.foreach_get("loop_start", starts)
    owners = numpy.repeat(numpy.arange(len(starts)), numpy.diff(numpy.append(starts, len(loops))))
    loop_corners = corners[loops]
    taken = seeds.copy()
    while True:
        marked = numpy.zeros(int(corners.max()) + 1, dtype=bool)
        marked[loop_corners[taken[owners]]] = True
        touching = numpy.zeros(len(starts), dtype=bool)
        touching[owners[marked[loop_corners]]] = True
        reached = touching & open_to & ~taken
        if not reached.any():
            return taken
        taken |= reached


def _world_triangles(
    objects: list[bpy.types.Object], skipped: list[numpy.ndarray] | None = None
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The objects' triangles in world space, leaving out those of each object's skipped faces.
    positions, triangles, offset = [], [], 0
    for index, obj in enumerate(objects):
        mesh = obj.data
        corners = triangle_corners(mesh).astype(numpy.int64)
        if skipped is not None:
            owners = numpy.empty(len(mesh.loop_triangles), dtype=numpy.int32)
            mesh.loop_triangles.foreach_get("polygon_index", owners)
            corners = corners[~skipped[index][owners]]
        positions.append(_in_world(obj, vertex_positions(mesh)))
        triangles.append(corners + offset)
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
