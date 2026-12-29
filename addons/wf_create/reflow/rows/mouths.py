# Openings of the quads where the shape itself has none are closed. One with an odd number of edges
# cannot be filled with quads alone: a row of quads from it to another odd one makes both even.
from collections.abc import Iterator
from itertools import combinations

import numpy

from ...services.polylines import point_tree
from ...services.surface_gaps import border_loops
from ...services.surface_grid import Grid
from ..native import NearestPlaces
from ..quad_mesh import QuadMesh, unique_pairs
from .extra_row import way_across, with_row
from .pits import joined_places
from .ring_grid import ring_grid

# On a shape with borders of its own, an opening of fewer edges than this that stays so many quads
# off all of them is not one of the shape. A border that drew back is none either.
_FEW_EDGES = 25
_OFF_THE_BORDER = 1.5
# The largest opening that is filled, how many pairs of odd ones are tried and joined at most.
_MOST_EDGES = 60
_PAIRS, _MOST_JOINED = 12, 30
# Two openings face each other when their vertices are this near the other one, in quads.
_FACING_EDGES = 8
_FACING = 0.75
_FACING_FARTHEST = 1.5


def openings(mesh: QuadMesh, border: numpy.ndarray, quad: float) -> list[list[int]]:
    # `border`: places on the borders of the shape. Each opening runs as a quad there would.
    found = [loop for loop in border_loops(mesh.quads) if len(loop) > 2]
    if not len(border) or not found:
        return found
    tree = point_tree(border)
    return [
        loop
        for loop in found
        if len(loop) < _FEW_EDGES
        and tree.nearest(mesh.points[loop])[1].min() > _OFF_THE_BORDER * quad
    ]


def without_openings(
    mesh: QuadMesh, border: numpy.ndarray, quad: float, nearest: NearestPlaces
) -> QuadMesh:
    if not openings(mesh, border, quad):
        return mesh
    mesh = _joined_plates(mesh, border, quad)
    mesh = _made_even(mesh, border, quad)
    for opening in sorted(openings(mesh, border, quad), key=len):
        mesh = _filled(mesh, opening, quad, nearest) or mesh
    return mesh


def _sides_twice(quads: numpy.ndarray) -> int:
    # Sides that two quads have the same way round: there may be some, but never more than before.
    sides = numpy.stack((quads, numpy.roll(quads, -1, axis=1)), axis=2).reshape(-1, 2)
    return len(sides) - len(unique_pairs(sides, directed=True))


def _fits(quads: numpy.ndarray, before: numpy.ndarray) -> bool:
    return _sides_twice(quads) <= _sides_twice(before)


def _simple(opening: list[int]) -> bool:
    return len(set(opening)) == len(opening)


def _filled(
    mesh: QuadMesh, opening: list[int], quad: float, nearest: NearestPlaces
) -> QuadMesh | None:
    if len(opening) % 2 or not _simple(opening) or len(opening) > _MOST_EDGES:
        return None
    joined = joined_places(mesh.quads, opening)
    grid = ring_grid(mesh.points[opening], quad, joined)
    if grid is None:
        return None
    quads = numpy.concatenate((mesh.quads, grid.named(opening, len(mesh.points))))
    if not _fits(quads, mesh.quads):
        return None
    inside = nearest(grid.inside)[0] if len(grid.inside) else grid.inside
    return QuadMesh(numpy.concatenate((mesh.points, inside)), quads)


def _made_even(mesh: QuadMesh, border: numpy.ndarray, quad: float) -> QuadMesh:
    odd = _odd(mesh, border, quad)
    for _ in range(_MOST_JOINED):
        for joined in _with_two_joined(mesh, odd):
            left = _odd(joined, border, quad)
            # Where walls hang together in one edge a row may leave both as odd as they were.
            if len(left) < len(odd):
                mesh, odd = joined, left
                break
        else:
            return mesh
    return mesh


def _odd(mesh: QuadMesh, border: numpy.ndarray, quad: float) -> list[list[int]]:
    return [ring for ring in openings(mesh, border, quad) if len(ring) % 2 and _simple(ring)]


def _with_two_joined(mesh: QuadMesh, odd: list[list[int]]) -> Iterator[QuadMesh]:
    # With a row between two of them, the nearest ones first.
    middles = numpy.array([mesh.points[ring].mean(axis=0) for ring in odd])
    pairs = sorted(
        (float(numpy.linalg.norm(middles[second] - middles[first])), second, first)
        for first, second in combinations(range(len(odd)), 2)
    )
    grid = Grid.of(mesh.quads, len(mesh.points))
    for _, second, first in pairs[:_PAIRS]:
        inside = ~grid.border
        inside[odd[second]] = inside[odd[first]] = True
        way = way_across(mesh, odd[second], odd[first], inside)
        row = with_row(mesh, way) if way is not None else None
        if row is not None and _fits(row[0].quads, mesh.quads):
            yield row[0]


def _joined_plates(mesh: QuadMesh, border: numpy.ndarray, quad: float) -> QuadMesh:
    # A thin closed plate that came without its narrow edge has an opening on each wall, close to
    # each other all the way round: filled one by one, each would get a wall of its own.
    while True:
        rings = [
            ring
            for ring in openings(mesh, border, quad)
            if _simple(ring) and len(ring) >= _FACING_EDGES
        ]
        pairs = _close_pairs(mesh.points, rings, _FACING_FARTHEST * quad)
        tried = (_joined_pair(mesh, rings[one], rings[other], quad) for one, other in pairs)
        joined = next((each for each in tried if each is not None), None)
        if joined is None:
            return mesh
        mesh = joined


def _close_pairs(points: numpy.ndarray, rings: list[list[int]], reach: float) -> numpy.ndarray:
    # The rings whose boxes are no farther from each other than that.
    low = numpy.array([points[ring].min(axis=0) for ring in rings]).reshape(-1, 1, 3)
    high = numpy.array([points[ring].max(axis=0) for ring in rings]).reshape(-1, 1, 3)
    apart = numpy.maximum(low - high.transpose(1, 0, 2), low.transpose(1, 0, 2) - high)
    return numpy.argwhere(numpy.tril((apart <= reach).all(axis=2), -1))


def _joined_pair(mesh: QuadMesh, one: list[int], other: list[int], quad: float) -> QuadMesh | None:
    if (len(one) - len(other)) % 2 or set(one) & set(other):
        return None
    points = mesh.points
    away = numpy.concatenate((_away(points, one, other), _away(points, other, one)))
    if away.mean() > _FACING * quad or away.max() > _FACING_FARTHEST * quad:
        return None
    band = _band(points, one, other)
    if any(len(set(corners)) < 4 for corners in band):
        return None
    quads = numpy.concatenate((mesh.quads, band))
    return QuadMesh(points, quads) if _fits(quads, mesh.quads) else None


def _away(points: numpy.ndarray, ring: list[int], other: list[int]) -> numpy.ndarray:
    # How far the vertices of one ring are from the edges of another.
    starts = points[other]
    ways = numpy.roll(starts, -1, axis=0) - starts
    offsets = points[ring][:, None] - starts[None]
    along = (offsets * ways[None]).sum(axis=2) / numpy.maximum((ways * ways).sum(axis=1), 1e-18)
    nearest = numpy.clip(along, 0, 1)[:, :, None] * ways[None]
    return numpy.linalg.norm(offsets - nearest, axis=2).min(axis=1)


def _band(points: numpy.ndarray, one: list[int], other: list[int]) -> list[list[int]]:
    # Quads between two rings that run opposite ways, by the shortest edges across. A ring with more
    # edges gives two of them to some quads.
    count, facing = len(one), len(other)
    across = numpy.linalg.norm(points[one][:, None] - points[other][None], axis=2)
    least, best = numpy.inf, None
    for start in numpy.argsort(across[0])[:3]:
        order = (start - numpy.arange(facing + 1)) % facing
        squared = across[numpy.arange(count + 1) % count][:, order] ** 2
        costs, steps = _steps_across(squared)
        if costs[count, facing] < least:
            least, best = costs[count, facing], (steps, order)
    steps, order = best
    first, second = [*one, one[0]], [other[at] for at in order]
    band, i, j = [], count, facing
    while i or j:
        along, aside = steps[i, j]
        near = first[i - along : i + 1]
        far = second[j - aside : j + 1]
        band.append([*near, *reversed(far)])
        i, j = i - along, j - aside
    return band


def _steps_across(
    squared: numpy.ndarray,
) -> tuple[numpy.ndarray, dict[tuple[int, int], tuple[int, int]]]:
    costs, steps = numpy.full(squared.shape, numpy.inf), {}
    costs[0, 0] = 0
    for i, j in numpy.ndindex(squared.shape):
        for along, aside in ((1, 1), (2, 0), (0, 2)):
            if i < along or j < aside:
                continue
            cost = costs[i - along, j - aside] + squared[i, j]
            if cost < costs[i, j]:
                costs[i, j], steps[i, j] = cost, (along, aside)
    return costs, steps
