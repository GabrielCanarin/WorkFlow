# What was laid on one side laid on the other, point for point, where the quads there are the
# mirrored ones.
import numpy

from ...services.polylines import point_tree
from ...services.surface_topology import outline_of
from ..quad_mesh import QuadMesh
from .ground import Ground, Relaid
from .measures import shapes_of

# In quads: how far the middle of a quad and a point may lie from what is across from them, how
# near the middle plane a point stays on it, and how far one has to move to count as moved.
_QUAD_ACROSS, _POINT_ACROSS, _ON_MIDDLE, _MOVED = 0.4, 0.6, 0.1, 1e-9
# As a cosine: how far the worst corner may face from the surface.
_FOLDED = 0.1


def on_both_sides(mesh: QuadMesh, relaid: Relaid, ground: Ground) -> QuadMesh | None:
    # None where the quads on the other side are not the same, or both would run into one another.
    count, after = len(mesh.points), relaid.mesh
    away = numpy.linalg.norm(after.points[:count] - mesh.points, axis=1)
    moved = numpy.flatnonzero(away > _MOVED * ground.quad)
    touched = numpy.flatnonzero(numpy.isin(mesh.quads, moved).any(axis=1))
    touched = numpy.union1d(relaid.replaced, touched)
    others = _quads_across(mesh, touched, ground)
    across = None if others is None else _points_across(mesh, touched, others, ground)
    if across is None:
        return None
    replaced = others[numpy.searchsorted(touched, relaid.replaced)]
    loop, other_loop = (outline_of(mesh.quads[own].tolist()) for own in (relaid.replaced, replaced))
    if other_loop is None or set(across[loop].tolist()) != set(other_loop):
        return None
    beside = _beside_middle(mesh, moved, across, ground)
    twins = across[beside]
    if len(numpy.unique(twins)) < len(twins) or numpy.isin(twins, beside).any():
        return None
    points = numpy.concatenate((after.points, ground.mirrored(after.points[count:])))
    points[numpy.setdiff1d(moved, beside), 0] = ground.mirror
    points[twins] = ground.mirrored(after.points[beside])
    both = QuadMesh(points, _quads(mesh, relaid, replaced, across))
    changed = numpy.concatenate((twins, numpy.arange(count, len(points))))
    return both if _is_sound(both, changed, ground) else None


def _quads_across(mesh: QuadMesh, chosen: numpy.ndarray, ground: Ground) -> numpy.ndarray | None:
    tree = point_tree(mesh.points[mesh.quads].mean(axis=1))
    middles = ground.mirrored(mesh.points[mesh.quads[chosen]]).mean(axis=1)
    found = [tree.find(middle)[1:] for middle in middles.tolist()]
    others = numpy.array([quad for quad, _ in found])
    if max(away for _, away in found) > _QUAD_ACROSS * ground.quad:
        return None
    return others if len(numpy.unique(others)) == len(others) else None


def _points_across(
    mesh: QuadMesh, chosen: numpy.ndarray, others: numpy.ndarray, ground: Ground
) -> numpy.ndarray | None:
    # For each point of the chosen quads the one across from it, -1 for the rest: corner by corner,
    # as the mirrored quad turns the other way. None where two quads do not agree.
    corners, mirrored = mesh.quads[chosen], ground.mirrored(mesh.points[mesh.quads[chosen]])
    turned = [numpy.roll(mesh.quads[others][:, ::-1], shift, axis=1) for shift in range(4)]
    away = [numpy.linalg.norm(mesh.points[own] - mirrored, axis=2) for own in turned]
    best = numpy.argmin([each.sum(axis=1) for each in away], axis=0)
    each_quad = numpy.arange(len(chosen))
    twins, away = numpy.array(turned)[best, each_quad], numpy.array(away)[best, each_quad]
    across = numpy.full(len(mesh.points), -1)
    across[corners] = twins
    if (across[corners] != twins).any() or away.max() > _POINT_ACROSS * ground.quad:
        return None
    return across


def _beside_middle(
    mesh: QuadMesh, moved: numpy.ndarray, across: numpy.ndarray, ground: Ground
) -> numpy.ndarray:
    # The points that get a mirrored twin: the others stay on the middle plane.
    off = mesh.points[moved][:, 0] - ground.mirror
    side = numpy.sign(numpy.mean(off))
    on_middle = (off * side < _ON_MIDDLE * ground.quad) | (across[moved] == moved)
    return moved[~on_middle]


def _quads(
    mesh: QuadMesh, relaid: Relaid, replaced: numpy.ndarray, across: numpy.ndarray
) -> numpy.ndarray:
    count, stay = len(mesh.points), len(mesh.quads) - len(relaid.replaced)
    stays, new = relaid.mesh.quads[:stay], relaid.mesh.quads[stay:]
    left = numpy.setdiff1d(numpy.arange(len(mesh.quads)), relaid.replaced)
    made = len(relaid.mesh.points) - count
    twins = numpy.where(new >= count, new + made, across[numpy.minimum(new, count - 1)])
    return numpy.concatenate((stays[~numpy.isin(left, replaced)], new, twins[:, ::-1]))


def _is_sound(mesh: QuadMesh, changed: numpy.ndarray, ground: Ground) -> bool:
    quads = mesh.quads[numpy.isin(mesh.quads, changed).any(axis=1)]
    middles = mesh.points[quads].mean(axis=1)
    facing = [ground.walls.find_nearest(middle)[1] for middle in middles.tolist()]
    upright = shapes_of(QuadMesh(mesh.points, quads), numpy.array(facing)).upright
    return bool(upright.min() > _FOLDED)
