# Takes the small relief off a surface, like laces, wires, stitches and engraving, and keeps its
# steps and corners. It is the plain shape an artist starts from; the relief goes to the normal map.
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy
from mathutils import Vector
from mathutils.interpolate import poly_3d_calc

from . import solid
from .surface_topology import Surface, triangle_tree, unit, vertex_sum

# In quads: the width of what goes, and how far a place may drift from where it was.
_WIDTH, _DRIFT = 1.2, 6.0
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
# numpy lets go of Python while it works, so the pairs are shared out. More threads than this only
# take more memory.
_THREADS, _PIECE = 4, 1 << 18

# The two places of each pair.
Pairs = tuple[numpy.ndarray, numpy.ndarray]


def without_relief(surface: Surface, quad: float) -> Surface:
    calm = _calm_normals(surface, _WIDTH * quad)
    return surface if calm is None else surface.moved(_laid_on(surface, calm, _DRIFT * quad))


def with_relief(
    places: numpy.ndarray, plain: numpy.ndarray, triangles: numpy.ndarray, detailed: numpy.ndarray
) -> numpy.ndarray:
    # Places on the plain shape, moved as far as the shape under them had moved.
    tree, gone = triangle_tree(plain, triangles), detailed - plain
    moved = numpy.empty_like(places)
    found, _, faces, _ = tree.nearest(places)
    for index, (nearest, triangle) in enumerate(zip(found.tolist(), faces.tolist(), strict=True)):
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
    # With a width that is a number of numpy's own numpy adds up in doubles: the library does not.
    if solid.LIBRARY and type(width) is float:
        return solid.calm_normals(
            middles,
            given,
            areas,
            width=width,
            reach=_REACH * width,
            same_side=_SAME_SIDE,
            corner=_CORNER,
            rounds=_ROUNDS,
            most=_MOST,
        )
    with ThreadPoolExecutor(_THREADS) as threads:
        pairs = _pairs_within(middles, _REACH * width, threads)
        if pairs is None:
            return None
        beside = _for_pairs(_turned, given, pairs, threads) > _SAME_SIDE
        pairs = pairs[0][beside], pairs[1][beside]
        weight = numpy.exp(-_for_pairs(_apart, middles, pairs, threads) / (2 * width**2))
        shares, alike = [areas[ends] for ends in pairs], numpy.float32(1)
        for _ in range(_ROUNDS + 1):
            calm = _pulled_together(given, areas, pairs, (weight * alike, shares), threads)
            turned = _for_pairs(_apart, calm.astype(numpy.float32), pairs, threads)
            alike = numpy.exp(-turned / (2 * _CORNER**2))
    return calm


def _pulled_together(
    given: numpy.ndarray,
    areas: numpy.ndarray,
    pairs: Pairs,
    weights: tuple[numpy.ndarray, list[numpy.ndarray]],
    threads: ThreadPoolExecutor,
) -> numpy.ndarray:
    # The mean of the directions around each triangle, of which every pair weighs what it says times
    # the area of the other one.
    weight, shares = weights
    pulls = [weight * share for share in shares]

    def total(end: int, axis: int) -> numpy.ndarray:
        other = 1 - end
        values = pulls[other] * numpy.take(given[:, axis], pairs[other])
        return numpy.bincount(pairs[end], values, len(given))

    columns = [[threads.submit(total, end, axis) for end in range(2)] for axis in range(3)]
    return unit(
        numpy.stack(
            [
                areas * given[:, axis] + first.result() + second.result()
                for axis, (first, second) in enumerate(columns)
            ],
            axis=1,
        )
    )


def _for_pairs(
    compare: Callable[[numpy.ndarray, numpy.ndarray], numpy.ndarray],
    values: numpy.ndarray,
    pairs: Pairs,
    threads: ThreadPoolExecutor,
) -> numpy.ndarray:
    # A piece at a time, small enough to stay in the cache.
    def piece(start: int) -> numpy.ndarray:
        ends = slice(start, start + _PIECE)
        return compare(*(numpy.take(values, end[ends], axis=0) for end in pairs))

    starts = range(0, max(len(pairs[0]), 1), _PIECE)
    return numpy.concatenate(list(threads.map(piece, starts)))


def _turned(one: numpy.ndarray, other: numpy.ndarray) -> numpy.ndarray:
    # The cosine between the two directions of each pair.
    return numpy.einsum("pa,pa->p", one, other)


def _apart(one: numpy.ndarray, other: numpy.ndarray) -> numpy.ndarray:
    # The square of how far apart each pair is.
    step = one - other
    return numpy.einsum("pa,pa->p", step, step)


def _pairs_within(places: numpy.ndarray, reach: float, threads: ThreadPoolExecutor) -> Pairs | None:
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

    def close_ones(span: Pairs) -> Pairs:
        start, counts = span
        one = numpy.repeat(numpy.arange(len(keys)), counts)
        other = numpy.arange(counts.sum()) + numpy.repeat(
            start - numpy.cumsum(counts) + counts, counts
        )
        ends = numpy.take(places, one, axis=0), numpy.take(places, other, axis=0)
        close = _apart(*ends) < reach**2
        return order[one[close]], order[other[close]]

    first, second = zip(*threads.map(close_ones, spans), strict=True)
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
    if solid.LIBRARY:
        return solid.laid(points, triangles, sides, hold, steps=_STEPS, enough=_ENOUGH)
    uses = (numpy.bincount(start, minlength=count) + numpy.bincount(end, minlength=count))[:, None]

    def pulled(places: numpy.ndarray) -> numpy.ndarray:
        beside = vertex_sum(count, start, places[end]) + vertex_sum(count, end, places[start])
        return (uses + hold) * places - beside

    # Conjugate gradients, from where the points are.
    left_over = vertex_sum(count, end, sides) - vertex_sum(count, start, sides)
    left_over = left_over + hold * points - pulled(points)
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
