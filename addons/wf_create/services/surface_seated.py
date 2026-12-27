# Puts a row of quads right on its rim where the quads are too crowded to let it through step by
# step: the whole patch around it is laid out again at once, from the places of the row.
from dataclasses import dataclass

import numpy
from mathutils.bvhtree import BVHTree

from .polylines import Line, point_tree
from .surface_fit import Hold, folded_vertices, on_surface
from .surface_grid import Grid, side_of_quads
from .surface_opened import opened
from .surface_topology import grown, neighbour_mean

# In quads: a vertex this far from its rim is not on it, and one that has to go farther than the
# second is in a row that goes back and forth.
_OFF, _REACH = 0.2, 2.0
# How many rings around are laid out again, wider when the first folds, and in how many rounds.
_RINGS, _ROUNDS = (3, 5, 8), 120
_FEWEST = 6


@dataclass(frozen=True)
class Bed:
    # What the rows lie on.
    grid: Grid
    walls: BVHTree
    hold: Hold


def seated_row(
    points: numpy.ndarray, row: list[int], rim: Line, taken: numpy.ndarray, bed: Bed
) -> numpy.ndarray:
    # `rim` is sampled evenly. The vertices that are `taken` stay where they are.
    if len(row) < _FEWEST:
        return points
    side, tree = side_of_quads(points, bed.grid), point_tree(rim.points)
    found = [tree.find(place) for place in points[row].tolist()]
    off = numpy.array([away for *_, away in found]) > _OFF * side
    if not off.any() or len(off) - off.sum() < 2:
        return points
    vertices = numpy.array(row)
    places = _spread(numpy.array([sample for _, sample, _ in found]), off, rim)
    moved = numpy.linalg.norm(places - points[vertices], axis=1)
    for stretch in _stretches(off, rim.closed):
        if moved[stretch].max() > _REACH * side or taken[vertices[stretch]].any():
            continue
        seats = points.copy()
        seats[vertices] = places
        points = _laid_again(points, seats, (vertices, vertices[stretch]), taken, bed)
    return points


def _spread(samples: numpy.ndarray, off: numpy.ndarray, rim: Line) -> numpy.ndarray:
    # The place on the rim of every vertex of its row, evenly between the ones that are there.
    last, order = len(rim.points) - 1, numpy.arange(len(samples))
    along = samples.astype(float)
    if rim.closed:
        steps = (numpy.diff(along) + last / 2) % last - last / 2
        along = along[0] + numpy.concatenate(([0.0], numpy.cumsum(steps)))
    along = numpy.interp(order, order[~off], along[~off])
    if rim.closed:
        along %= last
    known = numpy.arange(last + 1)
    return numpy.stack([numpy.interp(along, known, axis) for axis in rim.points.T], axis=1)


def _stretches(off: numpy.ndarray, closed: bool) -> list[numpy.ndarray]:
    # The runs of the row that are off the rim.
    runs = numpy.split(numpy.arange(len(off)), numpy.flatnonzero(numpy.diff(off)) + 1)
    runs = [run for run in runs if off[run[0]]]
    if closed and len(runs) > 1 and off[0] and off[-1]:
        runs = [numpy.concatenate((runs[-1], runs[0])), *runs[1:-1]]
    return runs


def _laid_again(
    points: numpy.ndarray,
    seats: numpy.ndarray,
    rows: tuple[numpy.ndarray, numpy.ndarray],
    taken: numpy.ndarray,
    bed: Bed,
) -> numpy.ndarray:
    # `rows` are the whole row and the stretch of it that is off its rim.
    (row, stretch), quads, pairs = rows, bed.grid.quads, bed.grid.pairs
    folds, side = folded_vertices(points, quads).sum(), side_of_quads(points, bed.grid)
    fixed = taken.copy()
    fixed[row] = True
    for rings in _RINGS:
        near = numpy.zeros(len(points), dtype=bool)
        near[stretch] = True
        near = grown(near, pairs, rings)
        going = numpy.zeros(len(points), dtype=bool)
        going[row] = (near & ~taken)[row]
        moved, free = numpy.where(going[:, None], seats, points), near & ~fixed
        for _ in range(_ROUNDS):
            moved[free] = neighbour_mean(moved, pairs)[free]
        moved = bed.hold(moved)
        laid = bed.hold(on_surface(moved, free, quads, bed.walls, side))
        hold = _holding(bed.hold, fixed, moved)
        for tried in (laid, moved):
            clean = opened(tried, quads, bed.walls, hold)
            if folded_vertices(clean, quads).sum() <= folds:
                return clean
    return points


def _holding(hold: Hold, fixed: numpy.ndarray, seats: numpy.ndarray) -> Hold:
    return lambda points: numpy.where(fixed[:, None], seats, hold(points))
