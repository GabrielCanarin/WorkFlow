# How long every edge of a mesh should be: what the engine gave, evened along the rows and across
# them, with thinner rows beside the guides.
from dataclasses import dataclass

import numpy

from ...services.surface_grid import Grid, lengths_of
from ..sizes import Sizes
from .followed import Followed

_WEIGHT = 1.2
# In quads: the shortest an edge may be taken for, and the thinnest a row beside a guide gets.
_SHORTEST, _THINNEST = 0.12, 0.42
_EVEN_ROUNDS, _EVEN_SHARE = 25, 0.6
# The engine changes the sizes less than it is asked to: the rows are pulled to so many times what
# was painted.
_PAINTED = 1.5
# The rows from a guide on: how much of their width they get.
_BESIDE = (0.54, 0.73, 0.89)
_FADE_ROUNDS, _FADE_SHARE = 7, 0.5
# How much more a row counts that is wanted thinner, once it is by so much of its width.
_THIN_WEIGHT, _FULLY_THIN = 1.35, 0.2


@dataclass(frozen=True)
class Widths:
    lengths: numpy.ndarray
    weights: numpy.ndarray


def wanted_widths(
    points: numpy.ndarray,
    grid: Grid,
    quad: float,
    thin_beside: Followed | None,
    sizes: Sizes | None = None,
) -> Widths:
    goes_on = numpy.flatnonzero(grid.straight_on >= 0)
    side = grid.edge.ravel()
    ahead = side[goes_on], side[grid.straight_on[goes_on]]
    opposite = grid.edge[:, :2].T.ravel(), grid.edge[:, 2:].T.ravel()
    pairs = tuple(numpy.concatenate(both) for both in zip(opposite, ahead, strict=True))
    logs = numpy.log(lengths_of(points, grid) + 1e-9)
    logs = numpy.maximum(logs, numpy.log(_SHORTEST * quad))
    given, wanted = (0.0, 0.0) if sizes is None else _painted(points, grid, logs, sizes)
    lengths = numpy.exp(_evened(logs - given, pairs, _EVEN_ROUNDS, _EVEN_SHARE) + wanted)
    if thin_beside is None:
        return Widths(lengths, _WEIGHT / lengths)
    # The narrowing starts and ends little by little along the strip.
    beside = numpy.log(_beside(thin_beside, grid))
    beside = _evened(beside, opposite, _FADE_ROUNDS, _FADE_SHARE)
    narrow = numpy.exp(beside)
    thin = numpy.minimum(lengths, numpy.maximum(lengths * narrow, _THINNEST * quad))
    lengths = numpy.where(narrow < 0.995, thin, lengths)
    more = 1 + (_THIN_WEIGHT - 1) * numpy.minimum(1, -beside / _FULLY_THIN)
    return Widths(lengths, _WEIGHT / lengths * more)


def _painted(
    points: numpy.ndarray, grid: Grid, logs: numpy.ndarray, sizes: Sizes
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # How much of each length is there because it was painted, which is not to be evened out, and
    # how much of it there should be.
    asked, change, painted = sizes.at(points[grid.pairs].mean(axis=1))
    apart = asked - asked.mean()
    obeyed = max(float(apart @ logs) / max(float(apart @ apart), 1e-12), 0.0)
    given = obeyed * change
    return given, given + max(_PAINTED - obeyed, 0.0) * painted


def _evened(
    values: numpy.ndarray, pairs: tuple[numpy.ndarray, numpy.ndarray], rounds: int, share: float
) -> numpy.ndarray:
    one, other = pairs
    count = len(values)
    beside = numpy.bincount(one, minlength=count) + numpy.bincount(other, minlength=count)
    beside = numpy.maximum(beside, 1)
    for _ in range(rounds):
        around = numpy.bincount(one, values[other], count)
        around += numpy.bincount(other, values[one], count)
        values = (1 - share) * values + share * around / beside
    return values


def _beside(followed: Followed, grid: Grid) -> numpy.ndarray:
    # For each edge that leads away from a guide: how much of its length it should have.
    width = numpy.ones(len(grid.pairs))
    on = numpy.zeros(len(grid.valence), dtype=bool)
    on[list(followed.on)] = True
    leaves = numpy.flatnonzero(on[grid.start])
    ends = zip(grid.start[leaves].tolist(), grid.end[leaves].tolist(), strict=True)
    along = [
        bool(on[end] and set(followed.on[start]) & set(followed.on[end])) for start, end in ends
    ]
    leaves = leaves[~numpy.array(along, dtype=bool)]
    for share in _BESIDE:
        numpy.minimum.at(width, grid.edge.ravel()[leaves], share)
        leaves = leaves[~on[grid.end[leaves]] & (grid.straight_on[leaves] >= 0)]
        leaves = grid.straight_on[leaves]
    return width
