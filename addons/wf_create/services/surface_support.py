# Splits a row of quads that runs along a strong corner close to it, as an artist does. It is split
# from end to end, so every vertex keeps as many edges as it had, and the quads everywhere else stay
# large.
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import pairwise

import numpy

from .surface_grid import Grid, following, preceding
from .surface_matched import Row
from .surface_mirror import Seam

# How wide the quads beside a corner are, against the others.
NARROW = 0.34


@dataclass(frozen=True)
class Supported:
    points: numpy.ndarray
    quads: numpy.ndarray
    seam: Seam
    # The rows on the corners, with the vertices they got where a split went across them.
    rows: list[Row]


def rungs(grid: Grid, rows: Sequence[Row]) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The edges that go from a corner across the quads beside it, and which of their ends are on it.
    count = len(grid.valence)
    along = [numpy.stack((row.vertices[:-1], row.vertices[1:]), axis=1) for row in rows]
    ends = numpy.sort(numpy.concatenate([numpy.zeros((0, 2), dtype=int), *along]), axis=1)
    on_corner = numpy.isin(grid.pairs @ (count, 1), ends @ (count, 1))
    sides = numpy.flatnonzero(on_corner[grid.edge.ravel()])
    starts = numpy.zeros((len(grid.pairs), 2), dtype=bool)
    edges = grid.edge.ravel()
    for beside, corner in ((following, grid.end), (preceding, grid.start)):
        rung = edges[beside(sides)]
        starts[rung, (grid.pairs[rung, 1] == corner[sides]).astype(int)] = True
    return starts.any(axis=1), starts


def split_at(mesh: Supported, grid: Grid, row: int, shares: numpy.ndarray) -> Supported:
    # Each rung of the row gets a vertex at that share of the way from its first end to its second.
    points, cut = mesh.points, grid.row == row
    share = shares[cut, None]
    first, second = grid.pairs[cut].T
    added = points[first] * (1 - share) + points[second] * share
    names = numpy.full(len(cut), -1)
    names[cut] = len(points) + numpy.arange(len(added))
    quads, crossed = _divided(mesh.quads, names[grid.edge])
    # Where the row crosses itself.
    middles = numpy.concatenate((points, added))[crossed].mean(axis=1)
    on = numpy.concatenate((mesh.seam.on, mesh.seam.on[first] & mesh.seam.on[second]))
    count = len(points)
    between = dict(zip((grid.pairs[cut] @ (count, 1)).tolist(), names[cut].tolist(), strict=True))
    return Supported(
        numpy.concatenate((points, added, middles)),
        quads,
        replace(mesh.seam, on=on).reaching(len(points) + len(added) + len(middles)),
        [Row(each.line, _with_crossings(each.vertices, between, count)) for each in mesh.rows],
    )


def _divided(quads: numpy.ndarray, middle: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    # `middle` is the new vertex on each side of each quad, or -1. Also the four around the vertex
    # in the middle of the quads split both ways, which come after all the others.
    one_way, other_way = middle[:, 0] >= 0, middle[:, 1] >= 0
    pieces = [quads[~one_way & ~other_way]]
    for turn, split in ((0, one_way & ~other_way), (1, other_way & ~one_way)):
        a, b, c, d = numpy.roll(quads[split], -turn, axis=1).T
        ab, _, cd, _ = numpy.roll(middle[split], -turn, axis=1).T
        pieces += [numpy.stack(each, axis=1) for each in ((a, ab, cd, d), (ab, b, c, cd))]
    both = one_way & other_way
    around = middle[both]
    center = max(quads.max(initial=-1), middle.max(initial=-1)) + 1 + numpy.arange(len(around))
    for corner in range(4):
        before, after = around[:, corner - 1], around[:, corner]
        pieces.append(numpy.stack((quads[both, corner], after, center, before), axis=1))
    return numpy.concatenate(pieces), around


def _with_crossings(vertices: list[int], between: dict[int, int], count: int) -> list[int]:
    found = vertices[:1]
    for before, after in pairwise(vertices):
        key = min(before, after) * count + max(before, after)
        found += [between[key], after] if key in between else [after]
    return found
