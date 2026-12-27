# Ends the walls of a shape in one clean row: the edges nearest to the rim of a wall are joined into
# a single row all along it, and that row goes onto the rim.
from collections.abc import Sequence
from itertools import pairwise

import numpy
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from .polylines import Line, point_tree, resampled, smoothed
from .surface_fit import Hold
from .surface_grid import Grid, side_of_quads
from .surface_paths import Roads, cheapest_path
from .surface_seated import Bed, seated_row
from .surface_settle import arranged
from .surface_topology import grown, neighbour_lists

# In quads: how closely a rim is sampled, how far from it its row may be, and the shortest one.
_STEP, _REACH, _SHORTEST = 1 / 8, 2.0, 6.0
_LINE_BLUR = 24
# How much longer the way along the edges seems one quad away from the rim, and how much longer than
# its rim a row may be: past that it goes up and down across it.
_AWAY, _LONGER = 12.0, 1.35
_VISITS = 20_000
# How long an edge seems beside another stretch of the rim, and how many samples of it a row may go
# past its stop.
_ELSEWHERE, _BESIDE = 1000.0, 16
_TURNS = 2
# How many rows beside a rim make room for its own.
_ROOM = 8


def edged(
    points: numpy.ndarray, quads: numpy.ndarray, rims: Sequence[Line], walls: BVHTree, hold: Hold
) -> numpy.ndarray:
    # The most important rims first.
    grid = Grid.of(quads, len(points))
    side, neighbours = side_of_quads(points, grid), neighbour_lists(len(points), grid.pairs)
    lines = [
        smoothed(resampled(rim, _STEP * side), _LINE_BLUR)
        for rim in rims
        if rim.length > _SHORTEST * side
    ]
    trees = [point_tree(line.points) for line in lines]
    bed = Bed(grid, walls, hold)
    for _ in range(_TURNS):
        seats: dict[int, KDTree] = {}
        rows = []
        for line, tree in zip(lines, trees, strict=True):
            rows.append(_row(points, neighbours, line, tree, side))
            for vertex in rows[-1]:
                seats.setdefault(vertex, tree)
        if not seats:
            break
        seated = numpy.zeros(len(points), dtype=bool)
        seated[list(seats)] = True
        points = arranged(points, grid, seats, ~grown(seated, grid.pairs, _ROOM), walls, hold)
        # A row stays where the more important ones put it.
        taken = grid.border.copy()
        for line, row in zip(lines, rows, strict=True):
            points = seated_row(points, row, line, taken, bed)
            taken[row] = True
    return points


def _row(
    points: numpy.ndarray, neighbours: list[list[int]], line: Line, tree: KDTree, side: float
) -> list[int]:
    # The vertices of the row along a rim, or none.
    samples = line.points
    low, high = samples.min(axis=0) - _REACH * side, samples.max(axis=0) + _REACH * side
    near = numpy.flatnonzero(((points > low) & (points < high)).all(axis=1))
    away, along = numpy.full(len(points), _REACH), numpy.zeros(len(points), dtype=int)
    for vertex, place in zip(near.tolist(), points[near].tolist(), strict=True):
        _, along[vertex], distance = tree.find(place)
        away[vertex] = distance / side
    close = near[away[near] < _REACH]
    if not len(close):
        return []
    beside = point_tree(points[close])
    stops = numpy.linspace(0, len(samples) - 1, 4 if line.closed else 2).astype(int)
    ways = [int(close[beside.find(samples[stop])[1]]) for stop in stops]
    roads, costs = Roads(points.tolist(), neighbours), 1 + _AWAY * numpy.minimum(away, _REACH) ** 2
    row = ways[:1]
    for (start, goal), (first, last) in zip(pairwise(ways), pairwise(stops.tolist()), strict=True):
        # Around a closed rim the other way may look shorter.
        elsewhere = (along < first - _BESIDE) | (along > last + _BESIDE)
        elsewhere[[start, goal]] = False
        found = cheapest_path(
            roads, start, goal, numpy.where(elsewhere, _ELSEWHERE, costs), _VISITS
        )
        if found is None:
            return []
        row += found[1:]
    length = numpy.linalg.norm(numpy.diff(points[row], axis=0), axis=1).sum()
    return row if length < _LONGER * line.length + side else []
