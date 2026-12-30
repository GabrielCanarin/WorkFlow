# The quads within a line round a small busy place, as one piece whose edge a row can go round.
from collections import Counter
from collections.abc import Iterable, Sequence

import numpy

from ...services.surface_topology import half_edges
from ..quad_mesh import edges_of

# What a quad just outside the line has to lie within to fill a notch, and a hole in the piece to be
# filled, as shares of the line.
_WIDE, _NARROW, _HOLES = 1.45, 1.15, 1.3
_ROUNDS, _TOUCHES = 12, 6


def inside(places: numpy.ndarray, line: numpy.ndarray) -> numpy.ndarray:
    # Which places of the plane lie within a closed line.
    x, y = places.T
    within = numpy.zeros(len(places), dtype=bool)
    for (x1, y1), (x2, y2) in zip(line, numpy.roll(line, -1, axis=0), strict=True):
        if y1 != y2:
            left = x < (x2 - x1) * (y - y1) / (y2 - y1) + x1
            within ^= ((y1 > y) != (y2 > y)) & left
    return within


class Openings:
    def __init__(
        self,
        quads: numpy.ndarray,
        near: numpy.ndarray,
        flat: numpy.ndarray,
        across: numpy.ndarray | None,
    ) -> None:
        # near: the quads round the form, in rising order. flat: where the points of the mesh lie.
        # across: for a form between two alike sides which of the near quads lies across from each,
        # or -1.
        self._near, self._corners = near, quads[near]
        self._middles = flat[self._corners].mean(axis=1)
        self._away = numpy.linalg.norm(self._middles, axis=1)
        self._beside = self._neighbours()
        self._across = None if across is None else across.tolist()

    def within(self, line: numpy.ndarray) -> Iterable[numpy.ndarray]:
        # The openings that a line may stand for: with its notches filled, those that go farther out
        # first, and with no more filled than has to be.
        for fills, room in ((True, _WIDE), (True, _NARROW), (False, _WIDE)):
            chosen = inside(self._middles, line)
            self._put_on_both_sides(chosen)
            self._smooth(chosen, inside(self._middles, line * room), fills)
            if chosen.any():
                self._make_whole(chosen, line)
                yield self._near[chosen]

    def _neighbours(self) -> list[list[int]]:
        # The near quads across each side of a near quad.
        sides = half_edges(self._corners)
        number = {side: at for at, side in enumerate(map(tuple, edges_of(self._corners).tolist()))}
        at_edge: list[list[int]] = [[] for _ in number]
        for at, side in enumerate(numpy.sort(sides, axis=1).tolist()):
            at_edge[number[tuple(side)]].append(at // 4)
        beside: list[list[int]] = [[] for _ in self._corners]
        for quads in at_edge:
            if len(quads) == 2:
                beside[quads[0]].append(quads[1])
                beside[quads[1]].append(quads[0])
        return beside

    def _put_on_both_sides(self, chosen: numpy.ndarray) -> None:
        for quad, other in enumerate(self._across or ()):
            if other >= 0 and chosen[other]:
                chosen[quad] = True

    def _pair(self, quad: int) -> list[int]:
        if self._across is None or self._across[quad] < 0:
            return [quad]
        return [quad, self._across[quad]]

    def _smooth(self, chosen: numpy.ndarray, room: numpy.ndarray, fills: bool) -> None:
        # Fills notches, takes off bumps, until the edge has no inner corner that can go.
        for _ in range(_ROUNDS):
            changed = False
            for quad, beside in enumerate(self._beside):
                taken = [other for other in beside if chosen[other]]
                if chosen[quad]:
                    if len(taken) <= 1:
                        chosen[self._pair(quad)] = False
                        changed = True
                elif len(beside) == 4 and room[quad] and self._is_notch(taken, fills):
                    chosen[self._pair(quad)] = True
                    changed = True
            if not changed:
                break

    def _is_notch(self, taken: Sequence[int], fills: bool) -> bool:
        if len(taken) != 2:
            return len(taken) > 2
        # Two neighbours that meet in a corner.
        first, second = (set(self._corners[quad].tolist()) for quad in taken)
        return fills and bool(first & second)

    def _make_whole(self, chosen: numpy.ndarray, line: numpy.ndarray) -> None:
        # One piece without holes that touches itself nowhere.
        for _ in range(_TOUCHES):
            start = int(numpy.argmin(self._away + 1e9 * ~chosen))
            piece = self._reached(start, chosen)
            outside = self._reached(int(numpy.argmax(self._away)), ~piece)
            chosen[:] = piece | (~outside & inside(self._middles, line * _HOLES))
            touching = self._touching(self._corners[chosen])
            if not touching:
                break
            chosen |= numpy.isin(self._corners, touching).any(axis=1)

    def _reached(self, start: int, chosen: numpy.ndarray) -> numpy.ndarray:
        # What can be reached from a quad through the chosen ones.
        reached, waiting = numpy.zeros(len(chosen), dtype=bool), [start]
        reached[start] = True
        while waiting:
            for other in self._beside[waiting.pop()]:
                if chosen[other] and not reached[other]:
                    reached[other] = True
                    waiting.append(other)
        return reached

    @staticmethod
    def _touching(quads: numpy.ndarray) -> list[int]:
        # The points where the edge meets itself.
        sides = set(map(tuple, half_edges(quads).tolist()))
        starts = Counter(start for start, end in sides if (end, start) not in sides)
        return [point for point, count in starts.items() if count > 1]
