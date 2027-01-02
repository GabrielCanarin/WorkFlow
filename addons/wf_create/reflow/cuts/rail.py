# A cut as a rail: the vertices on both sides of it slide along it until they are in the same
# places, as far from each other as they can be, with one on every sharp corner it goes over.
import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

import numpy

from ...services.polylines import Line, lengths_along, placed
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
        # How far along it each one is. places: one after the other, like the cut. Where it comes
        # back close beside itself, as on both faces of cloth, the ones before tell which of its
        # stretches a place belongs to.
        lengths = numpy.linalg.norm(numpy.roll(places, -1, axis=0) - places, axis=1)
        if not self.closed:
            lengths[-1] = 0
        near = [self._near(place, float(numpy.median(lengths))) for place in places]
        if all(len(along) == 1 for along, _ in near):
            return numpy.concatenate([along for along, _ in near])
        return self._followed(near, lengths)

    def between(self, along: numpy.ndarray, other: float) -> numpy.ndarray:
        # How far it is from each of them to the other one along the cut.
        return numpy.abs(self._shortest(along - other))

    def _near(self, place: numpy.ndarray, room: float) -> tuple[numpy.ndarray, numpy.ndarray]:
        # How far along it a place may be: where it is closest, and where that is on every other
        # stretch that is not much farther, each with how far away it is.
        away = numpy.linalg.norm(self.points[: _FINE + (not self.closed)] - place, axis=1)
        before, after = numpy.roll(away, 1), numpy.roll(away, -1)
        if not self.closed:
            before[0] = after[-1] = numpy.inf
        low = numpy.flatnonzero((away <= before) & (away <= after) & (away < away.min() + room))
        along, found = low * self.length / _FINE, []
        for at in numpy.argsort(away[low], kind="stable").tolist():
            if (self.between(along[found], along[at]) > room).all():
                found.append(at)
        return along[found], away[low[found]]

    def _followed(
        self, near: Sequence[tuple[numpy.ndarray, numpy.ndarray]], lengths: numpy.ndarray
    ) -> numpy.ndarray:
        # The row that is closest to the places and always goes the same way, as far as they do from
        # one to the next (Viterbi 1967). It starts at the one there is the least doubt about.
        first = min(range(len(near)), key=lambda at: len(near[at][0])) if self.closed else 0
        order = [(first + at) % len(near) for at in range(len(near))]
        ways = [self._one_way(near, lengths, order), self._one_way(near, -lengths, order)]
        along = numpy.empty(len(near))
        along[order] = min(ways, key=lambda way: way[0])[1]
        return along

    def _one_way(
        self,
        near: Sequence[tuple[numpy.ndarray, numpy.ndarray]],
        steps: numpy.ndarray,
        order: Sequence[int],
    ) -> tuple[float, list[float]]:
        # steps: from each place to the next one, below zero to go back along the cut.
        price, came = near[order[0]][1] ** 2, []
        for before, at in itertools.pairwise(order):
            along, away = near[at]
            gone = self._shortest(along[:, None] - near[before][0])
            ways = price + (gone - steps[before]) ** 2
            came.append(ways.argmin(axis=1))
            price = ways.min(axis=1) + away**2
        chosen = int(price.argmin())
        found = [float(near[order[-1]][0][chosen])]
        for at, back in zip(order[-2::-1], came[::-1], strict=True):
            chosen = int(back[chosen])
            found.append(float(near[at][0][chosen]))
        return float(price.min()), found[::-1]

    def runs_back(self, along: numpy.ndarray) -> bool:
        return bool(self._steps(along).sum() < 0)

    def evenly(self, count: int) -> numpy.ndarray:
        # The places of so many quads.
        along = numpy.linspace(0, self.length, count + 1)
        return self.at(self._evened(along[:-1] if self.closed else along, numpy.linspace(0, 1, 2)))

    def crowd(
        self, along: Sequence[numpy.ndarray], weights: Sequence[float] | None = None
    ) -> numpy.ndarray:
        # How crowded the vertices of all sides are on the mean: which share of them comes before
        # each place of the rail, from 0 to 1.
        every = numpy.linspace(0, self.length, len(self.points))
        return numpy.average([self._passed(way, every) for way in along], axis=0, weights=weights)

    def _passed(self, along: numpy.ndarray, every: numpy.ndarray) -> numpy.ndarray:
        along = numpy.sort(along)
        if self.closed:
            along = numpy.concatenate((along - self.length, along, along + self.length))
        passed = numpy.interp(every, along, numpy.arange(len(along), dtype=float))
        return (passed - passed[0]) / max(passed[-1] - passed[0], 1)

    def crowded(self, crowd: numpy.ndarray, count: int) -> numpy.ndarray:
        # So many places as crowded as that.
        return self._reached(crowd, numpy.arange(count) / (count if self.closed else count - 1))

    def shared(
        self, along: Sequence[numpy.ndarray], crowd: numpy.ndarray
    ) -> tuple[list[int], numpy.ndarray]:
        # How many vertices each side is turned to be beside the first one, and where all of them
        # go: halfway, and then as crowded as they are on the mean.
        own = self._unrolled(along[0])
        found = [(0, own), *(self._turned(own, other) for other in along[1:])]
        halfway = numpy.mean([way for _, way in found], axis=0)
        return [shift for shift, _ in found], self._evened(halfway, crowd)

    def _evened(self, along: numpy.ndarray, crowd: numpy.ndarray) -> numpy.ndarray:
        # Even is what has the same share of the crowd between each of them.
        along, held = self._on_corners(along)
        share = self._share(crowd, along)
        for _ in range(_EVEN_ROUNDS):
            before, after = numpy.roll(share, 1), numpy.roll(share, -1)
            before[0] -= 1
            after[-1] += 1
            pull = _EVEN * (before + after - 2 * share)
            pull[held] = 0
            share = share + pull
        return numpy.where(held, along, self._reached(crowd, share))

    def _share(self, crowd: numpy.ndarray, along: numpy.ndarray) -> numpy.ndarray:
        # Which share of the crowd comes before each place. It goes on past the end of a ring.
        turns = numpy.floor(along / self.length) if self.closed else 0.0
        every = numpy.linspace(0, self.length, len(crowd))
        return turns + numpy.interp(along - turns * self.length, every, crowd)

    def _reached(self, crowd: numpy.ndarray, share: numpy.ndarray) -> numpy.ndarray:
        # The place where that share of the crowd has come.
        turns = numpy.floor(share) if self.closed else 0.0
        every = numpy.linspace(0, self.length, len(crowd))
        return turns * self.length + numpy.interp(share - turns, crowd, every)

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
        return self._shortest(numpy.diff(along))

    def _shortest(self, ways: numpy.ndarray) -> numpy.ndarray:
        half = self.length / 2
        return (ways + half) % self.length - half if self.closed else ways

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
