# The search for closed rows of exactly so many edges round a sleeve. A row is worth what the quads
# beyond it are worth, less the irregular vertices it leaves and how crooked it runs.
#
# The worth of all quads beyond a row is carried by the edges of a tree over the quads: a row that
# closes round the sleeve crosses each branch that starts beyond it once more one way than the
# other. So every edge has a price of its own and the search is exact.
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy

from ..native import LIBRARY, THREADS, address, as_indices
from .faces import Side
from .sleeve import Sleeve

NEAR, FAR = 0, 1

# A row goes on over so many quads on its left at most.
_WIDEST_TURN = 8
# In quads: how far from both borders a row may cross the cut.
_FROM_BORDER = 1.3
# What an edge costs that is not as long as a quad, that does not run level, that leaves one quad or
# far too many on its left.
_UNEVEN, _SLANTED, _TIGHT, _WIDE = 0.05, 0.06, 0.3, 2.0


@dataclass(frozen=True)
class ClosedRow:
    sleeve: Sleeve
    vertices: list[int]
    # Of a near row with all quads beyond it, of a far one less those beyond it: both together with
    # the quads between them.
    worth: float

    @cached_property
    def along(self) -> float:
        return float(self.sleeve.chart.along[self.vertices].mean())

    @cached_property
    def turning(self) -> list[int]:
        # The vertices the way round that the turn rises.
        rises = sum(_turn_steps(self.sleeve, self.vertices)) >= 0
        return self.vertices if rises else self.vertices[::-1]

    @cached_property
    def rising(self) -> tuple[numpy.ndarray, numpy.ndarray]:
        # The turn of each vertex, in rising order, and how far along it is.
        chart, vertices = self.sleeve.chart, self.turning
        steps = _turn_steps(self.sleeve, vertices)
        turns = chart.turn[vertices[0]] + numpy.r_[0, numpy.cumsum(steps[:-1])]
        return turns, chart.along[vertices]


def _turn_steps(sleeve: Sleeve, vertices: Sequence[int]) -> list[float]:
    turn, jumps = sleeve.chart.turn, sleeve.chart.jumps
    return [
        turn[end] + jumps.get((start, end), 0) - turn[start]
        for start, end in zip(vertices, [*vertices[1:], vertices[0]], strict=True)
    ]


@dataclass(frozen=True)
class Prices:
    # What each quad is worth to have beyond the row, what each vertex costs to be left irregular,
    # which ones are irregular now and what a row gains along an edge.
    quads: numpy.ndarray
    vertices: numpy.ndarray
    irregular: numpy.ndarray
    edges: Mapping[Side, float]


class RowSearch:
    def __init__(self, sleeve: Sleeve, quad: float) -> None:
        self._sleeve, chart = sleeve, sleeve.chart
        sides = numpy.array(sorted({tuple(sorted(side)) for side in sleeve.faces.left}))
        # Every edge both ways, one after the other.
        self._edges = numpy.stack((sides, sides[:, ::-1]), axis=1).reshape(-1, 2)
        self._number = {side: at for at, side in enumerate(map(tuple, self._edges.tolist()))}
        self._jumps = numpy.array([chart.jumps.get(side, 0) for side in self._number])
        start, end = self._edges.T
        self._steps = self._steps_between()
        length = numpy.linalg.norm(chart.points[start] - chart.points[end], axis=1) / quad
        slope = numpy.abs(chart.along[start] - chart.along[end])
        self._crooked = _UNEVEN * numpy.abs(length - 1.0) + _SLANTED * slope**2
        self._along = (chart.along[start] + chart.along[end]) / 2
        self._turns = chart.turn[end] + self._jumps - chart.turn[start]

    def rows(self, counts: Sequence[int], prices: Prices) -> list[dict[int, list[ClosedRow]]]:
        # For the near end and the far one the best rows of each count, one for each edge that
        # crosses the cut.
        gained = [prices.edges.get(side, 0.0) for side in self._number]
        cost = self._crooked + self._carried(prices.quads) - numpy.array(gained)
        steps = self._step_costs(prices)
        inside = (self._along > _FROM_BORDER) & (self._along < self._sleeve.length - _FROM_BORDER)
        ways = (1, -1) if self._left_is_near() else (-1, 1)
        return [
            self._closed(numpy.flatnonzero(inside & (self._jumps == way)), counts, cost, steps)
            for way in ways
        ]

    def _steps_between(self) -> numpy.ndarray:
        # From each edge to every one that goes on from its end: both edges, how many quads lie on
        # the left between them, and the vertex.
        quads, left = self._sleeve.faces.rows, self._sleeve.faces.left
        ends = {*self._sleeve.near, *self._sleeve.far}
        steps = []
        for number, (start, middle) in enumerate(self._number):
            if middle in ends:
                continue
            before = start
            for turned in range(1, _WIDEST_TURN + 1):
                quad = left.get((before, middle))
                if quad is None:
                    break
                row = quads[quad]
                before = row[(row.index(middle) + 1) % 4]
                if before == start:
                    break
                steps.append((number, self._number[middle, before], turned, middle))
        steps = numpy.array(steps).reshape(-1, 4)
        return steps[numpy.argsort(steps[:, 1], kind="stable")]

    def _step_costs(self, prices: Prices) -> numpy.ndarray:
        # Two quads on the left leave a regular vertex. The price of a vertex that is irregular
        # already goes back to the row, for the quads on its left.
        _, _, turned, vertex = self._steps.T
        price = prices.vertices[vertex]
        quads = numpy.bincount(self._sleeve.quads.ravel(), minlength=len(prices.vertices))
        had = price * prices.irregular[vertex] * turned / numpy.maximum(1, quads)[vertex]
        cost = numpy.abs(turned - 2) * price - had
        cost += numpy.where(turned == 1, _TIGHT, 0)
        return cost + numpy.where(numpy.abs(turned - 2) > 1, _WIDE, 0)

    def _carried(self, worth: numpy.ndarray) -> numpy.ndarray:
        # For each edge what lies beyond it on the tree, from the near border on.
        faces, near = self._sleeve.faces, set(self._sleeve.near)
        entered, order = {}, []
        for quad, row in enumerate(faces.rows):
            for side in zip(row, (*row[1:], row[0]), strict=True):
                if near.issuperset(side) and side[::-1] not in faces.left and quad not in entered:
                    entered[quad] = side
                    order.append(quad)
        for quad in order:
            for side, other in faces.beside(quad):
                if other is not None and other not in entered:
                    entered[other] = side
                    order.append(other)
        beyond, carried = worth.astype(float), numpy.zeros(len(self._edges))
        for quad in reversed(order):
            side = entered[quad]
            carried[self._number[side]] += beyond[quad]
            carried[self._number[side[::-1]]] -= beyond[quad]
            before = faces.left.get(side[::-1])
            if before is not None:
                beyond[before] += beyond[quad]
        return carried

    def _left_is_near(self) -> bool:
        # Whether the quads on the left of an edge that turns the right way lie nearer than it.
        left = numpy.array([self._sleeve.faces.left.get(side, -1) for side in self._number])
        sure = (left >= 0) & (numpy.abs(self._turns) > 0.02)
        nearer = self._sleeve.middles_along[left[sure]] < self._along[sure]
        return (nearer == (self._turns[sure] > 0)).mean() > 0.5

    def _closed(
        self,
        starts: numpy.ndarray,
        counts: Sequence[int],
        cost: numpy.ndarray,
        step_costs: numpy.ndarray,
    ) -> dict[int, list[ClosedRow]]:
        rows: dict[int, list[ClosedRow]] = {count: [] for count in counts}
        for count, edges, value in self._cheapest(starts, sorted(counts), cost, step_costs):
            vertices = self._edges[edges, 0].tolist()
            # A row that meets itself is none.
            if len(set(vertices)) == count:
                rows[count].append(ClosedRow(self._sleeve, vertices, -value))
        return rows

    def _cheapest(
        self,
        starts: numpy.ndarray,
        counts: Sequence[int],
        cost: numpy.ndarray,
        step_costs: numpy.ndarray,
    ) -> list[tuple[int, numpy.ndarray, float]]:
        longest = max(counts)
        wanted = numpy.zeros(longest + 1, dtype=numpy.int8)
        wanted[counts] = 1
        cost, step_costs = cost.astype(numpy.float32), step_costs.astype(numpy.float32)
        cost, step_costs = numpy.ascontiguousarray(cost), numpy.ascontiguousarray(step_costs)
        first, second = as_indices(self._steps[:, 0]), as_indices(self._steps[:, 1])
        cut, starts = (self._jumps != 0).astype(numpy.int8), as_indices(starts)
        edges = numpy.empty((len(starts), len(counts), longest), dtype=numpy.int32)
        values = numpy.empty((len(starts), len(counts)), dtype=numpy.float32)
        LIBRARY.limbs_closed_rows(
            len(self._edges),
            address(cost),
            address(cut),
            len(first),
            address(first),
            address(second),
            address(step_costs),
            len(starts),
            address(starts),
            longest,
            address(wanted),
            address(edges),
            address(values),
            THREADS,
        )
        return [
            (count, edges[start, at, :count], float(values[start, at]))
            for at, count in enumerate(counts)
            for start in range(len(starts))
            if numpy.isfinite(values[start, at])
        ]
