# A piece of surface that runs round a limb, opened flat: how far along the limb each place is and
# how far round. The turn goes from 0 to 1 and jumps where the piece is cut open.
import itertools
from collections.abc import Mapping
from dataclasses import dataclass

import numpy

from .terrain import LevelLines, edge_stiffness, girth, relaxed

_FIELD_ROUNDS = 8000
_LEAST_STIFFNESS = 1e-300
# The way along a piece is measured from so many level lines, end to end.
_LEVELS = 41

# What the turn jumps by along an edge that crosses the cut, for each way over it.
Jumps = Mapping[tuple[int, int], int]


@dataclass(frozen=True)
class Chart:
    points: numpy.ndarray
    triangles: numpy.ndarray
    # In quads from the near border, and in whole turns.
    along: numpy.ndarray
    turn: numpy.ndarray
    jumps: Jumps

    def flat_corners(self) -> numpy.ndarray:
        # For each corner of each triangle where it lies, the triangle in one piece over the cut.
        flat = numpy.stack((self.along[self.triangles], self.turn[self.triangles]), axis=2)
        for number, (first, *others) in enumerate(self.triangles.tolist()):
            for corner, other in enumerate(others, 1):
                flat[number, corner, 1] += self.jumps.get((first, other), 0)
        return flat

    def places_at(self, wanted: numpy.ndarray) -> numpy.ndarray:
        # The places on the surface with this way along and this turn.
        flat = self.flat_corners()
        first, second, third = flat[:, 0], flat[:, 1], flat[:, 2]
        across, down = second - first, third - first
        double = across[:, 0] * down[:, 1] - across[:, 1] * down[:, 0]
        double = numpy.where(numpy.abs(double) < 1e-14, 1e-14, double)
        found, shares = [], []
        for along, turn in wanted:
            ahead = along - first[:, 0]
            round_ = turn + numpy.round(first[:, 1] - turn) - first[:, 1]
            two = (ahead * down[:, 1] - round_ * down[:, 0]) / double
            three = (across[:, 0] * round_ - across[:, 1] * ahead) / double
            share = numpy.stack((1 - two - three, two, three), axis=1)
            best = int(share.min(axis=1).argmax())
            inside = numpy.clip(share[best], 0, 1)
            found.append(best)
            shares.append(inside / inside.sum())
        corners = self.points[self.triangles[found]]
        return (corners * numpy.array(shares).reshape(-1, 3, 1)).sum(axis=1)


@dataclass(frozen=True)
class Measured:
    # How far from the near border each place is, and how long the loops round the piece are at
    # even steps, all in quads.
    along: numpy.ndarray
    steps: numpy.ndarray
    girths: numpy.ndarray


def measured(lines: LevelLines, field: numpy.ndarray, quad: float) -> Measured | None:
    # field: from 0 at the near border to 1 at the far one. None where the piece is not one sleeve.
    levels = [lines.at(field, level) for level in numpy.linspace(0, 1, _LEVELS)[1:-1]]
    if not all(levels):
        return None
    loops = [max(level, key=girth) for level in levels]
    gaps = [
        numpy.median([numpy.linalg.norm(after - place, axis=1).min() for place in before[::2]])
        for before, after in itertools.pairwise(loops)
    ]
    steps = numpy.r_[0, numpy.cumsum([gaps[0], *gaps, gaps[-1]])] / quad
    girths = numpy.array([girth(loop) for loop in loops]) / quad
    along = numpy.interp(field, numpy.linspace(0, 1, _LEVELS), steps)
    return Measured(along, steps, numpy.r_[girths[0], girths, girths[-1]])


def field_over(
    points: numpy.ndarray,
    triangles: numpy.ndarray,
    fixed: numpy.ndarray,
    values: numpy.ndarray,
    jumps: Jumps | None = None,
) -> numpy.ndarray:
    # The smooth field with these values at the fixed places, which jumps where it is told to.
    count = len(points)
    names, first, second, weight = _edges(points, triangles)
    load = numpy.zeros(count)
    for (start, end), jump in (jumps or {}).items():
        edge = int(numpy.searchsorted(names, start * count + end))
        if start < end and edge < len(names) and names[edge] == start * count + end:
            load[start] += weight[edge] * jump
            load[end] -= weight[edge] * jump
    field, free = numpy.zeros(count), numpy.ones(count, dtype=bool)
    field[fixed], free[fixed] = values, False
    around = numpy.bincount(first, weight, count) + numpy.bincount(second, weight, count)
    stiffness = around + _LEAST_STIFFNESS
    return relaxed(first, second, weight, stiffness, field, free, _FIELD_ROUNDS, load)


def _edges(
    points: numpy.ndarray, triangles: numpy.ndarray
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    # Every edge once, by name and both ends, with how stiff it is.
    first, second, weight = edge_stiffness(points, triangles)
    names, numbers = numpy.unique(
        first.astype(numpy.int64) * len(points) + second, return_inverse=True
    )
    weight = numpy.bincount(numbers.ravel(), weight)
    return names, names // len(points), names % len(points), weight
