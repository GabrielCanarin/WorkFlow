# A cut as a rail: the vertices on both sides of it slide along it until they are in the same
# places, as far from each other as they can be, with one on every sharp corner it goes over.
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

import numpy

from ...services.polylines import Line, lengths_along, placed, point_tree
from ...services.surface_topology import unit

# How closely the vertices are placed on a cut.
_FINE = 4_000
# How far a vertex goes along the cut to be as far from the one before as from the one after.
_EVEN_ROUNDS, _EVEN = 30, 0.25
# A cut that turns more than this, as a cosine, within so much of a quad has a sharp corner.
_SHARP, _WITHIN = 0.77, 0.3


@dataclass(frozen=True)
class Rail:
    # Places with the same step between them, and how far along it its sharp corners are, the
    # sharpest first.
    points: numpy.ndarray
    length: float
    closed: bool
    corners: numpy.ndarray

    @classmethod
    def of(cls, line: Line, quad: float) -> Self:
        lengths = lengths_along(line.points)
        length = float(lengths[-1])
        points = placed(numpy.linspace(0, length, _FINE + 1), lengths, line.points)
        reach = max(1, round(_WITHIN * quad / length * _FINE))
        corners = _sharp(points, line.closed, reach) * length / _FINE
        return cls(points, length, line.closed, corners)

    def at(self, along: numpy.ndarray) -> numpy.ndarray:
        lengths = numpy.linspace(0, self.length, len(self.points))
        along = along % self.length if self.closed else along
        return placed(along, lengths, self.points)

    def nearest(self, places: numpy.ndarray) -> numpy.ndarray:
        # How far along it each one is.
        return point_tree(self.points).nearest(places)[0] * self.length / _FINE

    def runs_back(self, along: numpy.ndarray) -> bool:
        return bool(self._steps(along).sum() < 0)

    def evenly(self, count: int) -> numpy.ndarray:
        # The places of so many quads.
        along = numpy.linspace(0, self.length, count + 1)
        return self.at(self._evened(along[:-1] if self.closed else along))

    def shared(self, along: Sequence[numpy.ndarray]) -> tuple[list[int], numpy.ndarray]:
        # How many vertices each side is turned to be beside the first one, and where all of them
        # go: halfway, and then evenly.
        own = self._unrolled(along[0])
        found = [(0, own), *(self._turned(own, other) for other in along[1:])]
        halfway = numpy.mean([way for _, way in found], axis=0)
        return [shift for shift, _ in found], self._evened(halfway)

    def _evened(self, along: numpy.ndarray) -> numpy.ndarray:
        along, held = self._on_corners(along)
        for _ in range(_EVEN_ROUNDS):
            before, after = numpy.roll(along, 1), numpy.roll(along, -1)
            before[0] -= self.length
            after[-1] += self.length
            pull = _EVEN * (before + after - 2 * along)
            pull[held] = 0
            along = along + pull
        return along

    def _on_corners(self, along: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
        # And which vertices stay.
        along, held = along.copy(), numpy.zeros(len(along), dtype=bool)
        if not self.closed:
            along[[0, -1]] = 0, self.length
            held[[0, -1]] = True
        for corner in self.corners.tolist():
            away = along - corner
            if self.closed:
                away = (away + self.length / 2) % self.length - self.length / 2
            nearest = int(numpy.abs(away).argmin())
            if not held[nearest]:
                along[nearest] -= away[nearest]
                held[nearest] = True
        return along, held

    def _steps(self, along: numpy.ndarray) -> numpy.ndarray:
        steps = numpy.diff(along)
        half = self.length / 2
        return (steps + half) % self.length - half if self.closed else steps

    def _unrolled(self, along: numpy.ndarray) -> numpy.ndarray:
        return along[0] + numpy.concatenate(([0.0], numpy.cumsum(self._steps(along))))

    def _turned(self, own: numpy.ndarray, other: numpy.ndarray) -> tuple[int, numpy.ndarray]:
        if not self.closed:
            return 0, other
        best, found = numpy.inf, (0, other)
        for turn in range(len(other)):
            turned = self._unrolled(numpy.roll(other, -turn))
            turned += numpy.round((own - turned).mean() / self.length) * self.length
            apart = float(((own - turned) ** 2).sum())
            if apart < best:
                best, found = apart, (turn, turned)
        return found


def _sharp(points: numpy.ndarray, closed: bool, reach: int) -> numpy.ndarray:
    # Which of these places the line turns sharply at, the sharpest first.
    count = len(points) - 1
    here = numpy.arange(count) if closed else numpy.arange(reach, count - reach + 1)
    if not len(here):
        return here
    before, after = (
        points[(here + step) % count if closed else here + step] for step in (-reach, reach)
    )
    turns = (unit(points[here] - before) * unit(after - points[here])).sum(axis=1)
    found: list[int] = []
    for at in numpy.argsort(turns, kind="stable").tolist():
        if turns[at] > _SHARP:
            break
        apart = [abs(here[at] - other) for other in found]
        if all(min(away, count - away if closed else away) > 2 * reach for away in apart):
            found.append(int(here[at]))
    return numpy.array(found, dtype=float)
