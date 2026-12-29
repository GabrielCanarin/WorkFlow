# What every later step counts on: places that are numbers, triangles with three corners and each of
# them once, no point without a triangle, and neighbours that look out of the same side.
import numpy

from ..services.surface_topology import connected_labels, cross, vertex_sum

# How far both sides of a cut go back from it: a share of the way to the middle of their triangles.
_BACK = 0.05


def sound(points: numpy.ndarray, triangles: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    # A mesh with nothing wrong comes back as it is.
    triangles = numpy.asarray(triangles)
    finite = numpy.isfinite(points).all(axis=1)
    if not finite.all():
        triangles = triangles[finite[triangles].all(axis=1)]
    first, second, third = triangles.T
    flat = (first == second) | (second == third) | (third == first)
    if flat.any():
        triangles = triangles[~flat]
    if not _areas(points, triangles).sum() > 0:
        raise ValueError("The mesh has no surface.")
    if not _runs_once(triangles, len(points)):
        points, triangles = _facing_alike(points, _each_once(triangles))
    used = numpy.zeros(len(points), dtype=bool)
    used[triangles] = True
    if used.all():
        return points, triangles
    return points[used], (numpy.cumsum(used) - 1)[triangles].astype(triangles.dtype)


def _areas(points: numpy.ndarray, triangles: numpy.ndarray) -> numpy.ndarray:
    corners = points[triangles]
    across = cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    return numpy.linalg.norm(across, axis=1) / 2


def _runs_once(triangles: numpy.ndarray, count: int) -> bool:
    # Two triangles that face the same way run along their shared edge in opposite directions, and
    # one that is there twice runs along all of its edges twice.
    start, end = triangles.ravel(), numpy.roll(triangles, -1, axis=1).ravel()
    names = numpy.sort(start.astype(numpy.int64) * count + end)
    return not (names[1:] == names[:-1]).any()


def _each_once(triangles: numpy.ndarray) -> numpy.ndarray:
    once = numpy.unique(numpy.sort(triangles, axis=1), axis=0, return_index=True)[1]
    return triangles[numpy.sort(once)]


def _facing_alike(
    points: numpy.ndarray, triangles: numpy.ndarray
) -> tuple[numpy.ndarray, numpy.ndarray]:
    count = len(triangles)
    start, end = triangles.ravel(), numpy.roll(triangles, -1, axis=1).ravel()
    first, second, against = _neighbours(start, end, len(points))
    # Each triangle twice, as it is and turned over: the copies that agree hang together.
    one, other = first // 3, second // 3
    turned = numpy.where(against, count, 0)
    label = connected_labels(
        2 * count,
        numpy.concatenate((one, one + count)),
        numpy.concatenate((other + turned, other + count - turned)),
    )
    plain, over = label[:count], label[count:]
    turn = over < plain
    areas, body = _areas(points, triangles), numpy.minimum(plain, over)
    # The smaller part of each body is the one to turn.
    more = 2 * numpy.bincount(body, areas * turn, count) > numpy.bincount(body, areas, count)
    turn ^= more[body] & (plain != over)
    faced = triangles.copy()
    faced[turn] = faced[turn][:, ::-1]
    # A sheet with one side only cannot face one way: it is cut where the two ways meet.
    cut = against ^ turn[one] ^ turn[other]
    if not cut.any():
        return points, faced
    return _cut(points, triangles, turn, (first[~cut], second[~cut]))


def _neighbours(
    start: numpy.ndarray, end: numpy.ndarray, count: int
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    # The two sides of every edge that two triangles share, and whether both run the same way.
    low, high = numpy.minimum(start, end), numpy.maximum(start, end)
    names = low.astype(numpy.int64) * count + high
    order = numpy.argsort(names, kind="stable")
    _, at, uses = numpy.unique(names[order], return_index=True, return_counts=True)
    first, second = order[at[uses == 2]], order[at[uses == 2] + 1]
    return first, second, start[first] == start[second]


def _cut(
    points: numpy.ndarray,
    triangles: numpy.ndarray,
    turn: numpy.ndarray,
    sides: tuple[numpy.ndarray, numpy.ndarray],
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Every corner gets a point of its own, shared again over the edges that stay whole.
    corner = triangles.ravel()
    first, second = sides
    after = numpy.arange(len(corner)).reshape(-1, 3)
    after = numpy.roll(after, -1, axis=1).ravel()
    same = corner[first] == corner[second]
    here = numpy.where(same, second, after[second])
    there = numpy.where(same, after[second], second)
    own = connected_labels(
        len(corner), numpy.concatenate((first, after[first])), numpy.concatenate((here, there))
    )
    kept, renamed = numpy.unique(own, return_inverse=True)
    faced = renamed.reshape(-1, 3).astype(triangles.dtype)
    faced[turn] = faced[turn][:, ::-1]
    return _apart(points[corner[kept]], faced, corner[kept]), faced


def _apart(points: numpy.ndarray, triangles: numpy.ndarray, was: numpy.ndarray) -> numpy.ndarray:
    # Both sides of a cut a little back from it: later steps take points on one place for one.
    doubled = numpy.bincount(was)[was] > 1
    corners, middles = triangles.ravel(), points[triangles].mean(axis=1).repeat(3, axis=0)
    uses = numpy.bincount(corners, minlength=len(points))
    back = vertex_sum(len(points), corners, middles) / uses[:, None] - points
    return points + numpy.where(doubled[:, None], _BACK * back, 0)
