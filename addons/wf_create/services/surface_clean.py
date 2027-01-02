# Closes the tears of a mesh with voxels, so that the quads run over them, and pulls every other
# place back to where it was, so that no detail is lost.
import bpy
import numpy

from .surface_seal import is_shredded, sealed, without_grooves
from .surface_split import finer
from .surface_topology import (
    Walls,
    connected_labels,
    counted_edges,
    cross,
    halves,
    neighbour_mean,
    quad_edges,
    quad_vertex_normals,
    triangle_tree,
)
from .surface_voxels import grown_and_shrunk

# In quads: the voxel, and half the width of the widest gap to close.
_VOXEL, _REACH = 0.25, 0.45
# With longer borders than this it is a sheet, which has no inside to fill with voxels.
_OPEN = 8.0
# In quads: the longest edge of a sheet, whose triangles stay as they are. The voxels have none.
_LONGEST = 1.5
# In parts of the whole surface: how small a stray piece is, and how much of them all is let pass.
_STRAY, _STRAYS = 0.01, 0.05
# In voxels. Cloth thinner than a voxel would be gone, so the skin stays this far out until it is
# pulled back.
_SPARE = 0.6
# A place goes back to the original only where both face the same way: over a tear they do not.
_SAME_SIDE = 0.6
_UNSURE = 0.3
_BLUR = 3
# A part with fewer faces than this is dust.
_DUST = 200


def cleaned(
    points: numpy.ndarray,
    triangles: numpy.ndarray,
    quad: float,
    scene: bpy.types.Scene,
    gap: float | None = None,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # `quad` is the side of the quads to come. `gap`, for a shape of thin layers: half the width of
    # the widest one to close. Then no groove is filled either: it is the room between two layers.
    if quad <= 0:
        raise ValueError("The mesh has no surface, only loose points or lines.")
    pairs, uses = counted_edges(triangles)
    if _open_length(points, triangles, pairs, uses) > _OPEN * quad:
        return finer(points, triangles, _LONGEST * quad)
    if is_shredded(len(points), triangles, pairs):
        points, triangles = sealed(points, triangles, quad, scene)
    if gap is None:
        points, triangles = without_grooves(points, triangles, quad, scene)
    voxel, reach = _VOXEL * quad, (_REACH if gap is None else gap) * quad
    original = triangle_tree(points, triangles)
    with original.beside():
        offsets = reach, _SPARE * voxel - reach
        skin, quads = grown_and_shrunk(points, triangles, voxel, offsets, scene)
    if not len(quads):
        return points, triangles
    edges = quad_edges(quads)
    skin = _pulled_back(skin, quads, edges, original, quad)
    skin, quads = _without_scraps(skin, quads, edges)
    return skin, halves(quads)


def mended(
    points: numpy.ndarray, triangles: numpy.ndarray, quad: float, scene: bpy.types.Scene
) -> tuple[numpy.ndarray, numpy.ndarray] | None:
    # A closed mesh that came in shreds as one surface. None for every other one.
    pairs, uses = counted_edges(triangles)
    if not is_shredded(len(points), triangles, pairs):
        return None
    if _open_length(points, triangles, pairs, uses) > _OPEN * quad:
        return None
    return cleaned(points, triangles, quad, scene)


def _open_length(
    points: numpy.ndarray, triangles: numpy.ndarray, pairs: numpy.ndarray, uses: numpy.ndarray
) -> float:
    # `pairs`: the edges, and `uses`: how many triangles each of them has.
    borders = pairs[uses == 1]
    if not len(borders):
        return 0.0
    ends = points[borders]
    lengths = numpy.linalg.norm(ends[:, 0] - ends[:, 1], axis=1)
    # A few loose scraps beside a closed body do not make a sheet of it.
    part = connected_labels(len(points), pairs[:, 0], pairs[:, 1])
    corners = points[triangles]
    areas = numpy.linalg.norm(
        cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
    )
    share = numpy.bincount(part[triangles[:, 0]], areas, part.max() + 1) / areas.sum()
    stray = share < _STRAY
    if share[stray].sum() < _STRAYS:
        lengths = lengths[~stray[part[borders[:, 0]]]]
    return float(lengths.sum())


def _pulled_back(
    points: numpy.ndarray,
    quads: numpy.ndarray,
    edges: numpy.ndarray,
    original: Walls,
    quad: float,
) -> numpy.ndarray:
    normals, spare = quad_vertex_normals(points, quads), _SPARE * _VOXEL * quad
    places, facing = (found.astype(float) for found in original.nearest(points)[:2])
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
    used = numpy.zeros(len(points), dtype=bool)
    used[kept] = True
    return points[used], (numpy.cumsum(used) - 1)[kept]
