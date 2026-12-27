# Closes the tears of a mesh with voxels, so that the quads run over them, and pulls every other
# place back to where it was, so that no detail is lost.
import bpy
import numpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from .surface_seal import without_grooves
from .surface_topology import (
    Surface,
    connected_labels,
    counted_edges,
    cross,
    face_normals,
    halves,
    nearest_on,
    neighbour_mean,
    quad_edges,
    quad_vertex_normals,
    triangle_tree,
    unit,
    vertex_sum,
)
from .surface_voxels import grown_and_shrunk

# In quads: the voxel, and half the width of the widest gap to close.
_VOXEL, _REACH = 0.25, 0.45
# With longer borders than this it is a sheet, which has no inside to fill with voxels.
_OPEN = 8.0
# In voxels. Cloth thinner than a voxel would be gone, so the skin stays this far out until it is
# pulled back.
_SPARE = 0.6
# A place goes back to the original only where both face the same way: over a tear they do not.
_SAME_SIDE = 0.6
_UNSURE = 0.3
_BLUR = 3
# In quads: how deep a groove may be for its shape to come back, and how far out the look for it
# starts. As a cosine: how much its bottom may lean.
_DEEP, _ABOVE, _LEAN = 0.8, 0.1, 0.4
# A part with fewer faces than this is dust.
_DUST = 200

# In quads: how wide a groove has to be to stay as deep.
_NOTCH = 1.2


def cleaned(
    points: numpy.ndarray, triangles: numpy.ndarray, quad: float, scene: bpy.types.Scene
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # `quad` is the side of the quads to come.
    if quad <= 0:
        raise ValueError("The mesh has no surface, only loose points or lines.")
    if _open_length(points, triangles) > _OPEN * quad:
        return points, triangles
    points, triangles = without_grooves(points, triangles, quad, scene)
    voxel, reach = _VOXEL * quad, _REACH * quad
    skin, quads = grown_and_shrunk(points, triangles, voxel, (reach, _SPARE * voxel - reach), scene)
    if not len(quads):
        return points, triangles
    edges = quad_edges(quads)
    skin = _pulled_back(skin, quads, edges, triangle_tree(points, triangles), quad)
    skin, quads = _without_scraps(skin, quads, edges)
    return skin, halves(quads)


def with_grooves(
    points: numpy.ndarray, triangles: numpy.ndarray, original: BVHTree, quad: float
) -> numpy.ndarray:
    # The clean surface is what the rows are planned on. The shape they end on has the shallow
    # grooves back, such as the corner around a rivet.
    normals, areas = face_normals(points, triangles)
    facing = numpy.repeat(normals * areas[:, None], 3, axis=0)
    ways = unit(vertex_sum(len(points), triangles.ravel(), facing))
    starts, moved = points + _ABOVE * quad * ways, points.copy()
    for vertex, (start, inwards) in enumerate(zip(starts.tolist(), (-ways).tolist(), strict=True)):
        place, bottom, _, _ = original.ray_cast(start, inwards, (_ABOVE + _DEEP) * quad)
        if place is not None and bottom.dot(Vector(inwards)) < -_LEAN:
            moved[vertex] = place
    return moved


def with_shallow_notches(detailed: numpy.ndarray, plain: Surface, quad: float) -> numpy.ndarray:
    # A groove too narrow for the quads leaves teeth along a sole or a hem when one of their corners
    # falls into it. What stands out of the plain shape stays whole.
    pairs = plain.edges.pairs
    ways = unit(
        vertex_sum(
            len(detailed),
            plain.triangles.ravel(),
            numpy.repeat(plain.normals * plain.areas[:, None], 3, axis=0),
        )
    )
    depth = ((detailed - plain.points) * ways).sum(axis=1)[:, None]
    calm = depth
    step = numpy.linalg.norm(plain.points[pairs[:, 0]] - plain.points[pairs[:, 1]], axis=1).mean()
    for _ in range(round(2 * (_NOTCH * quad / float(step)) ** 2)):
        calm = neighbour_mean(calm, pairs)
    return detailed + (numpy.maximum(depth, numpy.minimum(calm, 0)) - depth) * ways


def _open_length(points: numpy.ndarray, triangles: numpy.ndarray) -> float:
    pairs, uses = counted_edges(triangles)
    ends = points[pairs[uses == 1]]
    return float(numpy.linalg.norm(ends[:, 0] - ends[:, 1], axis=1).sum())


def _pulled_back(
    points: numpy.ndarray,
    quads: numpy.ndarray,
    edges: numpy.ndarray,
    original: BVHTree,
    quad: float,
) -> numpy.ndarray:
    normals, spare = quad_vertex_normals(points, quads), _SPARE * _VOXEL * quad
    hits = [nearest_on(original, place, 2 * spare)[:2] for place in points.tolist()]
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


def _without_scraps(
    points: numpy.ndarray, quads: numpy.ndarray, edges: numpy.ndarray
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Without dust, and without the rooms that nothing leads into any more once the gaps are closed:
    # nobody sees them, and their skin faces inwards.
    part = connected_labels(len(points), edges[:, 0], edges[:, 1])[quads[:, 0]]
    faces = numpy.bincount(part)
    corners = points[quads]
    facing = cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])
    filled = numpy.bincount(part, (facing * corners.mean(axis=1)).sum(axis=1))
    outside = filled * filled[faces.argmax()] > 0
    kept = quads[((faces >= min(_DUST, faces.max())) & outside)[part]]
    used, renamed = numpy.unique(kept, return_inverse=True)
    return points[used], renamed.reshape(-1, 4)
