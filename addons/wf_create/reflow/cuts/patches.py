# A small piece cut out of a mesh, like a buckle: a grid of quads between the vertices that the
# parts around it have there, with its corners folded in where the piece has none.
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy

from ...core.mirror import Plane
from ...services.polylines import Line, farthest_apart, reflected
from ...services.surface_topology import (
    Walls,
    corner_shape,
    face_normals,
    halves,
    triangle_tree,
    unit,
)
from ..quad_mesh import QuadMesh
from ..rings.squared import squared, squares_of
from .bands import HIGH, facing_outwards
from .borders import ONE_PLACE
from .chart import Chart
from .rail import Rail

# In quads: a larger piece has rows of its own.
_LARGEST = 150
# A grid has at least so many quads along each side.
_FEWEST = 2
# In right angles: where the border turns more than this the piece has a corner.
_CORNER = 0.5
# What a folded corner costs beside the angles it saves, in right angles squared, what it costs when
# the quads come out longer one way than the other, and when they do on one side alone.
_FOLD, _LONG, _SKEWED = 0.1, 0.5, 2.0
# So many grids are relaxed a little, and the best of them all the way.
_TRIES, _FEW_ROUNDS, _ROUNDS = 16, 24, 120
# How much the worst quad counts beside all of them, and quads that are folded, and the worst piece
# that is good enough.
_WORST, _FOLDED, _GOOD = 0.2, 1.0, 0.3
# In quads: how far the piece may be from its grid.
_BESIDE = 1.0
_RIGHT, _LEAST = math.pi / 2, 1e-20


@dataclass(frozen=True)
class Patch:
    walls: Walls
    chart: Chart
    quad: float
    mirror: Plane | None = None
    # Where it is a strip, the numbers of the cuts along it, which get as many vertices.
    along: tuple[int, int] | None = None


@dataclass(frozen=True)
class _Grid:
    # Which vertices of the border its corners are, and which of them are folded: where the border
    # does not turn there is no quad in the corner, and those beside it meet there.
    corners: tuple[int, ...]
    folded: tuple[int, ...]


def patch_in(
    points: numpy.ndarray,
    triangles: numpy.ndarray,
    lines: Sequence[Line],
    quad: float,
    mirror: Plane | None,
) -> Patch | None:
    # lines: the cuts around the piece.
    area = float(face_normals(points, triangles)[1].sum())
    chart = None if area > _LARGEST * quad**2 else Chart.of(points, triangles)
    if chart is None:
        return None
    patch = Patch(triangle_tree(points, triangles), chart, quad, mirror)
    patch = replace(patch, along=_along(patch, lines))
    counts = [max(2 * round(line.length / quad / 2), _FEWEST) for line in lines]
    if patch.along is not None:
        one, other = patch.along
        counts[one] = counts[other] = 2 * round((counts[one] + counts[other]) / 4)
    sides = [Rail.of(line, quad).evenly(count) for line, count in zip(lines, counts, strict=True)]
    mesh, price = _best(patch, around(patch, sides, lines))
    return patch if price < _GOOD and _reaches(mesh, points[triangles].mean(axis=1), quad) else None


def _reaches(mesh: QuadMesh, places: numpy.ndarray, quad: float) -> bool:
    # Whether no place of the piece sticks out of the grid, as the fingers of a hand do.
    grid = triangle_tree(mesh.points, halves(mesh.quads))
    return bool(grid.nearest(places)[3].max() < _BESIDE * quad)


def around(
    patch: Patch, sides: Sequence[numpy.ndarray], lines: Sequence[Line]
) -> numpy.ndarray | None:
    # The places along each cut in one row around the piece.
    if lines[0].closed:
        return sides[0] if len(lines) == 1 else None
    left, room = list(sides), ONE_PLACE * patch.quad
    if patch.mirror is not None:
        left += [
            reflected(side, patch.mirror)
            for side in sides
            if numpy.linalg.norm(reflected(side[0], patch.mirror) - side[-1]) > room
        ]
    row = list(left.pop(0))
    while left:
        ends = [(at, back) for at in range(len(left)) for back in (False, True)]
        at, back = min(ends, key=lambda end: _apart(row[-1], left[end[0]][-1 if end[1] else 0]))
        side = left.pop(at)
        side = side[::-1] if back else side
        if _apart(row[-1], side[0]) > room:
            return None
        row.extend(side[1:])
    return numpy.array(row[:-1]) if _apart(row[0], row[-1]) <= room else None


def _apart(one: numpy.ndarray, other: numpy.ndarray) -> float:
    return float(numpy.linalg.norm(one - other))


def _along(patch: Patch, lines: Sequence[Line]) -> tuple[int, int] | None:
    found = None
    for one in range(len(lines)):
        for other in range(one + 1, len(lines)):
            first, second = lines[one], lines[other]
            if _shares_an_end(first, second, patch.quad):
                continue
            if farthest_apart(first, second) < min(HIGH * patch.quad, first.length, second.length):
                found = one, other
    return found


def _shares_an_end(one: Line, other: Line, quad: float) -> bool:
    ends = one.points[[0, -1], None] - other.points[None, [0, -1]]
    return bool(numpy.linalg.norm(ends, axis=2).min() < ONE_PLACE * quad)


def filled(patch: Patch, border: numpy.ndarray | None) -> QuadMesh | None:
    # None where the parts around it left it a border that no good grid fits.
    mesh, price = _best(patch, border)
    return _relaxed(patch, mesh, len(border), _ROUNDS) if price < _FOLDED else None


def _best(patch: Patch, border: numpy.ndarray | None) -> tuple[QuadMesh | None, float]:
    # None where no grid fits.
    best, least = None, numpy.inf
    if border is None or len(border) % 2 or len(border) < 4 * _FEWEST:
        return best, least
    for grid in _grids(patch, border)[:_TRIES]:
        mesh = _relaxed(patch, _laid(patch, border, grid), len(border), _FEW_ROUNDS)
        off = squares_of(mesh.points[mesh.quads]).off
        price = float(off.mean() + _WORST * off.max())
        price += 0 if _is_flat(patch, mesh) else _FOLDED
        if best is None or price < least:
            best, least = mesh, price
    return best, least


def _grids(patch: Patch, border: numpy.ndarray) -> list[_Grid]:
    # All that fit, the most likely ones first. The first two corners are free, and the other two
    # follow from them: sides across from each other have as many quads.
    count, turns = len(border), _turns(patch, border)
    folded = turns < _CORNER
    first, second, third_folded, last_folded = (
        each.ravel() for each in numpy.indices((count, count, 2, 2))
    )
    bends = numpy.stack((folded[first], folded[second], third_folded, last_folded)).astype(int)
    one = (second - first) % count
    three = one + bends[0] + bends[1] - bends[2] - bends[3]
    twice = count - one - three + bends[3] + bends[0] - bends[1] - bends[2]
    two = twice // 2
    steps = numpy.stack((one, two, three, count - one - two - three))
    corners = (
        first + numpy.cumsum(numpy.vstack((numpy.zeros_like(one), steps[:3])), axis=0)
    ) % count
    fits = (twice % 2 == 0) & (steps > 0).all(axis=0)
    fits &= (steps + bends + numpy.roll(bends, -1, axis=0) >= _FEWEST).all(axis=0)
    fits &= (folded[corners] == bends).all(axis=0)
    if patch.mirror is not None:
        # Alike on both sides of it.
        middle = int(numpy.abs(border[:, patch.mirror.axis] - patch.mirror.place).argmin())
        for pair in (corners[:2], corners[2:]):
            fits &= (pair.sum(axis=0) - 2 * middle) % count == 0
    # Each of them once, whichever corner it starts from.
    fits = numpy.flatnonzero(fits)
    fits = fits[numpy.unique(numpy.sort(corners[:, fits], axis=0), axis=1, return_index=True)[1]]
    corners, bends, steps = corners[:, fits], bends[:, fits], steps[:, fits]
    prices = _prices(border, turns, corners, bends, steps)
    return [
        _Grid(tuple(corners[:, at].tolist()), tuple(bends[:, at].tolist()))
        for at in numpy.argsort(prices, kind="stable").tolist()
    ]


def _turns(patch: Patch, border: numpy.ndarray) -> numpy.ndarray:
    # How much the border turns at each place on the surface, in right angles, towards the inside.
    ahead = unit(numpy.roll(border, -1, axis=0) - border)
    behind = numpy.roll(ahead, 1, axis=0)
    up = patch.walls.nearest(border)[1]
    across = (numpy.cross(behind, ahead) * up).sum(axis=1)
    turns = numpy.arctan2(across, (behind * ahead).sum(axis=1)) / _RIGHT
    # Once round is four of them.
    return turns if turns.sum() > 0 else -turns


def _prices(
    border: numpy.ndarray,
    turns: numpy.ndarray,
    corners: numpy.ndarray,
    bends: numpy.ndarray,
    steps: numpy.ndarray,
) -> numpy.ndarray:
    # Before anything is laid, by grid. Every corner that is not folded is a right angle.
    angles = ((1 - 2 * turns[corners]) * (1 - bends)).sum(axis=0)
    places = border[corners]
    sides = numpy.linalg.norm(places - numpy.roll(places, -1, axis=0), axis=2) + _LEAST
    quads = steps + bends + numpy.roll(bends, -1, axis=0)
    long = numpy.log((sides[0] + sides[2]) / quads[0] * quads[1] / (sides[1] + sides[3]))
    lengths = numpy.linalg.norm(numpy.roll(border, -1, axis=0) - border, axis=1)
    lengths = numpy.concatenate(([0.0], numpy.cumsum(numpy.tile(lengths, 2))))
    along = lengths[corners + steps] - lengths[corners]
    skewed = numpy.log(along[0] / along[2]) ** 2 + numpy.log(along[1] / along[3]) ** 2
    return angles + _FOLD * bends.sum(axis=0) + _LONG * long**2 + _SKEWED * skewed


def _is_flat(patch: Patch, mesh: QuadMesh) -> bool:
    # No quad is folded or faces away from the surface.
    corners = mesh.points[mesh.quads]
    facing = patch.walls.nearest(corners.mean(axis=1))[1]
    normals, sines = corner_shape(corners)
    return bool((sines > 0).all() and ((normals * facing).sum(axis=1) > 0).all())


def _laid(patch: Patch, border: numpy.ndarray, grid: _Grid) -> QuadMesh:
    count, around = len(border), _outline(grid, len(border))
    wide, high = (len(side) - 1 for side in around[:2])
    names = numpy.zeros((high + 1, wide + 1), dtype=numpy.int64)
    names[0], names[:, -1], names[-1, ::-1], names[::-1, 0] = around
    inside = (high - 1) * (wide - 1)
    names[1:-1, 1:-1] = count + numpy.arange(inside).reshape(high - 1, wide - 1)
    flat = numpy.empty((count + inside, 2))
    down, across = numpy.indices(names.shape)
    flat[names] = numpy.stack((across, down), axis=2)
    flat[list(grid.corners)] = (0, 0), (wide, 0), (wide, high), (0, high)
    cells = (names[:-1, :-1], names[:-1, 1:], names[1:, 1:], names[1:, :-1])
    quads = numpy.stack(cells, axis=2).reshape(-1, 4)
    places = patch.chart.places(border, flat[:count], flat[count:])
    points = numpy.concatenate((border, places))
    # The quad in a corner that is folded has two vertices in one place.
    ends = numpy.sort(quads, axis=1)
    quads = quads[(ends[:, 1:] != ends[:, :-1]).all(axis=1)]
    return facing_outwards(QuadMesh(points, quads), patch.walls)


def _outline(grid: _Grid, count: int) -> list[numpy.ndarray]:
    # By side of the grid the vertices of the border along it, from corner to corner. At a corner
    # that is folded the ones beside it are the same as the one on it.
    sides = []
    for at, corner in enumerate(grid.corners):
        after = grid.corners[(at + 1) % 4]
        side = (corner + numpy.arange((after - corner) % count + 1)) % count
        bends = grid.folded[at], grid.folded[(at + 1) % 4]
        sides.append(numpy.pad(side, bends, mode="edge"))
    return sides


def _relaxed(patch: Patch, mesh: QuadMesh, held: int, rounds: int) -> QuadMesh:
    # held: how many vertices of the border come first and stay.
    free = numpy.ones(len(mesh.points))
    free[:held] = 0
    return QuadMesh(squared(mesh, free, patch, rounds), mesh.quads)
