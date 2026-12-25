# Takes the small relief off a surface, like laces, wires, stitches and engraving, and keeps its
# steps and corners. It is the plain shape an artist starts from; the relief goes to the normal map.
import numpy
from mathutils import Vector
from mathutils.interpolate import poly_3d_calc

from .surface_topology import Surface, triangle_tree, unit

# In quads: the width of what goes before the rows are laid out, and from the shape the quads that
# stay are judged by. A rim or the step of a plate would turn the rows, but has to be there at last.
PLAIN, SHOWN = 1.2, 0.8
# In widths: how far a place may drift from where it was.
_DRIFT = 5.0
# How many widths away a place still counts.
_REACH = 1.7
# How different two directions are across a corner, and how many times the corners are looked for.
_CORNER, _ROUNDS = 0.35, 3
# As a cosine: the other side of a thin wall or of a wire has no say.
_SAME_SIDE = -0.1
# How many places may be compared with each one, on average. A sheet with one very dense corner has
# far more, and is left with its relief.
_MOST = 1_000
_STEPS, _ENOUGH = 400, 1e-7


def without_relief(surface: Surface, width: float) -> Surface:
    # Without what is narrower than `width`.
    calm = _calm_normals(surface, width)
    return surface if calm is None else surface.moved(_laid_on(surface, calm, _DRIFT * width))


def with_relief(
    places: numpy.ndarray, plain: numpy.ndarray, triangles: numpy.ndarray, detailed: numpy.ndarray
) -> numpy.ndarray:
    # Places on the plain shape, moved as far as the shape under them had moved.
    tree, gone = triangle_tree(plain, triangles), detailed - plain
    moved = numpy.empty_like(places)
    for index, place in enumerate(places.tolist()):
        nearest, _, triangle, _ = tree.find_nearest(place)
        corners = triangles[triangle]
        shares = poly_3d_calc([Vector(corner) for corner in plain[corners].tolist()], nearest)
        moved[index] = numpy.array(shares) @ gone[corners]
    return places + moved


def _calm_normals(surface: Surface, width: float) -> numpy.ndarray | None:
    # The rolling guidance filter (Zhang et al. 2014) on the way the triangles face. The mean over
    # the width knows nothing of the relief, and guides the next mean, which stops at the corners
    # that are left.
    # There are millions of pairs, and half the digits are plenty.
    middles, given, areas = (
        values.astype(numpy.float32)
        for values in (surface.middles(), surface.normals, surface.areas)
    )
    pairs = _pairs_within(middles, _REACH * width)
    if pairs is None:
        return None
    first, second = pairs
    beside = numpy.einsum("pa,pa->p", given[first], given[second]) > _SAME_SIDE
    first, second = first[beside], second[beside]
    weight = numpy.exp(-_apart(middles, first, second) / (2 * width**2))
    alike = numpy.float32(1)
    count = len(given)
    for _ in range(_ROUNDS + 1):
        to_first, to_second = weight * alike * areas[second], weight * alike * areas[first]
        calm = unit(
            numpy.stack(
                [
                    areas * given[:, axis]
                    + numpy.bincount(first, to_first * given[second, axis], count)
                    + numpy.bincount(second, to_second * given[first, axis], count)
                    for axis in range(3)
                ],
                axis=1,
            )
        )
        turned = _apart(calm.astype(numpy.float32), first, second)
        alike = numpy.exp(-turned / (2 * _CORNER**2))
    return calm


def _apart(values: numpy.ndarray, first: numpy.ndarray, second: numpy.ndarray) -> numpy.ndarray:
    # The square of how far apart each pair is.
    step = values[first] - values[second]
    return numpy.einsum("pa,pa->p", step, step)


def _pairs_within(
    places: numpy.ndarray, reach: float
) -> tuple[numpy.ndarray, numpy.ndarray] | None:
    # Every two places this close, once, or none if there are too many to hold. Only those in cells
    # side by side are compared.
    cells = numpy.floor((places - places.min(axis=0)) / reach).astype(numpy.int64) + 1
    _, rows, columns = cells.max(axis=0) + 2
    keys = (cells[:, 0] * rows + cells[:, 1]) * columns + cells[:, 2]
    order = numpy.argsort(keys, kind="stable")
    keys, places = keys[order], places[order]
    around = numpy.array(numpy.meshgrid(*[(-1, 0, 1)] * 3, indexing="ij")).reshape(3, -1).T
    steps = (around[:, 0] * rows + around[:, 1]) * columns + around[:, 2]
    spans = []
    for step in steps[steps >= 0].tolist():
        start = numpy.searchsorted(keys, keys + step, "left")
        if step == 0:
            start = numpy.arange(len(keys)) + 1
        last = numpy.searchsorted(keys, keys + step, "right")
        spans.append((start, numpy.maximum(last - start, 0)))
    if sum(int(counts.sum()) for _, counts in spans) > _MOST * len(places):
        return None
    found = []
    for start, counts in spans:
        one = numpy.repeat(numpy.arange(len(keys)), counts)
        other = numpy.arange(counts.sum()) + numpy.repeat(
            start - numpy.cumsum(counts) + counts, counts
        )
        close = _apart(places, one, other) < reach**2
        found.append((order[one[close]], order[other[close]]))
    first, second = zip(*found, strict=True)
    return numpy.concatenate(first), numpy.concatenate(second)


def _laid_on(surface: Surface, normals: numpy.ndarray, drift: float) -> numpy.ndarray:
    # The points whose triangles face these ways, or as near as they can together. Every side is
    # laid flat on its triangle's new plane, so the flank of a wire takes no more room than the
    # ground under it.
    points, triangles = surface.points, surface.triangles
    count = len(points)
    start, end = triangles.T.ravel(), numpy.roll(triangles, -1, axis=1).T.ravel()
    sides, facing = points[end] - points[start], numpy.tile(normals, (3, 1))
    side = numpy.linalg.norm(sides, axis=1).mean()
    sides = sides - (sides * facing).sum(axis=1)[:, None] * facing
    hold = 6 * (side / drift) ** 2
    uses = (numpy.bincount(start, minlength=count) + numpy.bincount(end, minlength=count))[:, None]

    def total(where: numpy.ndarray, values: numpy.ndarray) -> numpy.ndarray:
        return numpy.stack([numpy.bincount(where, one, count) for one in values.T], axis=1)

    def pulled(places: numpy.ndarray) -> numpy.ndarray:
        beside = total(start, places[end]) + total(end, places[start])
        return (uses + hold) * places - beside

    # Conjugate gradients, from where the points are.
    left_over = total(end, sides) - total(start, sides) + hold * points - pulled(points)
    placed, eased = points, left_over / (uses + hold)
    direction, size = eased, (left_over * eased).sum()
    enough = _ENOUGH * size
    for _ in range(_STEPS):
        if size <= enough:
            break
        step = pulled(direction)
        amount = size / (direction * step).sum()
        placed = placed + amount * direction
        left_over = left_over - amount * step
        eased = left_over / (uses + hold)
        following = (left_over * eased).sum()
        direction, size = eased + following / size * direction, following
    return placed
