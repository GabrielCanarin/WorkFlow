# The ways to take quads out of a mesh and leave only quads: a whole row closed up, three rows
# turned into one along a stretch, one quad closed across its corners, and an edge turned.
import itertools
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Self

import numpy

from .surface_grid import Grid, following, preceding
from .surface_quadrics import Quadrics
from .surface_topology import connected_labels

# How firmly a vertex stays between the ones it stands for when the shape does not hold it.
HOLD = 2e-3
# How much a long edge costs beside a lost shape: it keeps flat places from going empty.
_LENGTH = 1.5e-2
# What one more irregular vertex costs, and what one less is worth to a single quad, in quads.
_IRREGULAR, _REGULAR = 20.0, 10.0
# What an end costs by the edges its vertex has, in irregular vertices: it loses one of them.
_ENDS = {3: numpy.inf, 4: 1.0, 5: -0.3}
_CROWDED_END = -0.6
_SHORTEST = 3
# The vertices that become one where a row crosses itself.
_CROSSING = 4
# How far along a line a lap may end from where it starts, and over how many quads it may go.
_MOST_STEPS, _LONGEST_LAP = 4, 200
# A cost no quad is worth.
_NEVER = 1e3


@dataclass(frozen=True)
class Change:
    # What a quad less is worth, less what it costs.
    gain: float
    # The vertices that stay, near these places, and those that become one with them: `into` tells
    # which.
    kept: numpy.ndarray
    near: numpy.ndarray
    gone: numpy.ndarray
    into: numpy.ndarray
    lost: numpy.ndarray
    added: numpy.ndarray
    # Vertices besides those whose quads change.
    beside: numpy.ndarray

    @property
    def vertices(self) -> numpy.ndarray:
        return numpy.concatenate((self.kept, self.gone, self.beside))


_NO_QUADS = numpy.zeros((0, 4), dtype=numpy.int64)
_NOTHING, _FIRST = numpy.zeros(0, dtype=numpy.int64), numpy.zeros(1, dtype=numpy.int64)


def closed_rows(
    points: numpy.ndarray, grid: Grid, quadrics: Quadrics, worth: float
) -> Iterator[Change]:
    count = int(grid.row.max()) + 1
    cost = numpy.bincount(grid.row, _closing(points, grid, quadrics), count)
    crossings = grid.row[grid.edge[:, :2]]
    quads = numpy.bincount(crossings.ravel(), minlength=count)
    order = numpy.argsort(grid.row, kind="stable")
    rungs = numpy.split(order, numpy.cumsum(numpy.bincount(grid.row, minlength=count))[:-1])
    for row in numpy.flatnonzero(quads * worth > cost).tolist():
        joined = _joined(grid.pairs[rungs[row]])
        if joined is None:
            continue
        kept, gone, into = joined
        sharing = 1 + numpy.bincount(into, minlength=len(kept))
        near = points[kept]
        numpy.add.at(near, into, points[gone])
        yield Change(
            worth - cost[row] / quads[row],
            kept,
            near / sharing[:, None],
            gone,
            into,
            numpy.flatnonzero((crossings == row).any(axis=1)),
            _NO_QUADS,
            _NOTHING,
        )


def _closing(points: numpy.ndarray, grid: Grid, quadrics: Quadrics) -> numpy.ndarray:
    # What it costs to make one vertex of the two of each edge.
    ends = tuple(grid.pairs.T)
    near = (points[ends[0]] + points[ends[1]]) / 2
    cost = quadrics.gathered(ends).best_places(near, HOLD)[1]
    cost += _stretch(quadrics, ends, points[ends[0]] - points[ends[1]])
    # An edge between two borders would pinch the surface there.
    cost[grid.border[ends[0]] & grid.border[ends[1]] & (grid.uses == 2)] = numpy.inf
    return cost


def cut_laps(
    points: numpy.ndarray, grid: Grid, quadrics: Quadrics, worth: float
) -> Iterator[Change]:
    # A row that winds beside itself cannot be closed, but one lap of it can: from a rung to the
    # one a few steps along the same line. The quads on one side of the steps slide along them.
    gains = worth - numpy.minimum(_closing(points, grid, quadrics), _NEVER)
    course = _Course.of(grid, gains[grid.edge.ravel()])
    back = numpy.where(grid.across >= 0, grid.straight_on[grid.across], -1)
    back = numpy.where(back >= 0, grid.across[back], -1)
    ways = (grid.straight_on, grid.start, grid.end), (back, grid.end, grid.start)
    laps = [(*lap, way) for way in ways for lap in course.laps(way[0])]
    laps.sort(key=lambda lap: lap[0], reverse=True)
    taken = numpy.zeros(len(grid.pairs), dtype=bool)
    for gain, first, length, count, (steps, low, high) in laps:
        rungs = course.rungs(first, length)
        edges = grid.edge.ravel()[rungs]
        if taken[edges].any():
            continue
        taken[edges] = True
        climbed = [int(steps[first])]
        while len(climbed) < count:
            climbed.append(int(steps[climbed[-1]]))
        line = [low[first], *low[climbed], high[climbed[-1]]]
        beside = grid.quads[numpy.array(climbed) // 4]
        slid = beside.copy()
        for before, after in itertools.pairwise(line):
            slid[beside == after] = before
        kept, gone = low[rungs[1:]], high[rungs[1:]]
        yield Change(
            gain,
            kept,
            (points[kept] + points[gone]) / 2,
            gone,
            numpy.arange(length),
            numpy.concatenate((rungs[:-1], climbed)) // 4,
            slid,
            numpy.array(line[:-2]),
        )


@dataclass(frozen=True)
class _Course:
    # The sides in the order in which a walk along the rows crosses them, row after row: where
    # each one is, where its row starts, how long it is and whether it closes.
    order: numpy.ndarray
    place: numpy.ndarray
    start: numpy.ndarray
    length: numpy.ndarray
    closes: numpy.ndarray
    # What was gained up to each place.
    gained: numpy.ndarray

    @classmethod
    def of(cls, grid: Grid, gains: numpy.ndarray) -> Self:
        side = numpy.arange(grid.quads.size)
        onward = grid.across[side - side % 4 + (side + 2) % 4]
        first = numpy.ones(len(side), dtype=bool)
        first[onward[onward >= 0]] = False
        steps, seen = onward.tolist(), [False] * len(side)
        order, rows, closing = [], [], []
        for begun in (*numpy.flatnonzero(first).tolist(), *side.tolist()):
            if seen[begun]:
                continue
            rows.append(len(order))
            current = begun
            while current >= 0 and not seen[current]:
                seen[current] = True
                order.append(current)
                current = steps[current]
            closing.append(current >= 0)
        order, lengths = numpy.array(order), numpy.diff([*rows, len(order)])
        place = numpy.empty(len(side), dtype=numpy.int64)
        place[order] = side
        return cls(
            order,
            place,
            numpy.repeat(rows, lengths),
            numpy.repeat(lengths, lengths),
            numpy.repeat(closing, lengths),
            numpy.concatenate(([0.0], numpy.cumsum(gains[order]))),
        )

    def rungs(self, first: int, length: int) -> numpy.ndarray:
        place = self.place[first]
        start = self.start[place]
        along = place - start + numpy.arange(length + 1)
        return self.order[start + along % self.length[place]]

    def laps(self, steps: numpy.ndarray) -> Iterator[tuple[float, int, int, int]]:
        # What a quad less is worth, the side it starts at, its quads and its steps.
        reached = numpy.arange(len(steps))
        shortest, count = numpy.full(len(steps), _LONGEST_LAP + 1), numpy.zeros(len(steps), int)
        ends = numpy.zeros(len(steps), dtype=numpy.int64)
        for step in range(1, _MOST_STEPS + 1):
            reached = numpy.where(reached >= 0, steps[reached], -1)
            here, there = self.place, self.place[reached]
            along = there - here
            along += numpy.where((along < 0) & self.closes[here], self.length[here], 0)
            better = (reached >= 0) & (self.start[here] == self.start[there])
            better &= (along > 0) & (along < shortest)
            shortest[better], count[better], ends[better] = along[better], step, there[better]
        first = numpy.flatnonzero(count)
        here, there = self.place[first], ends[first]
        start = self.start[here]
        total = self.gained[there + 1] - self.gained[here + 1]
        whole = self.gained[start + self.length[here]] - self.gained[start]
        total += numpy.where(there < here, whole, 0)
        for found in numpy.flatnonzero(total > 0).tolist():
            side = int(first[found])
            length = int(shortest[side])
            yield float(total[found]) / length, side, length, int(count[side])


def _joined(
    rungs: numpy.ndarray,
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray] | None:
    # The vertices of a row that stay, those that go and into which. Where the row crosses itself
    # the four of a quad become one. None when it winds beside itself: more would.
    vertices, ends = numpy.unique(rungs, return_inverse=True)
    if len(vertices) == rungs.size:
        return rungs[:, 0], rungs[:, 1], numpy.arange(len(rungs))
    ends = ends.reshape(-1, 2)
    group = connected_labels(len(vertices), ends[:, 0], ends[:, 1])
    group, first, into, sharing = numpy.unique(
        group, return_index=True, return_inverse=True, return_counts=True
    )
    if sharing.max() > _CROSSING:
        return None
    gone = numpy.ones(len(vertices), dtype=bool)
    gone[first] = False
    return vertices[first], vertices[gone], into[gone]


def _stretch(
    quadrics: Quadrics, groups: tuple[numpy.ndarray, ...], apart: numpy.ndarray
) -> numpy.ndarray:
    size = (apart**2).sum(axis=1)
    if quadrics.ways is not None:
        wide = numpy.minimum(quadrics.wide[groups[0]], quadrics.wide[groups[-1]])
        along = (apart * quadrics.ways[groups[-1]]).sum(axis=1) ** 2
        size = along + (size - along) / wide**3
    return _LENGTH * sum(quadrics.areas[group] for group in groups) * size


def narrowed_rows(
    points: numpy.ndarray, grid: Grid, quadrics: Quadrics, worth: float
) -> Iterator[Change]:
    # The two rows beside a line of edges become one with the line, between two vertices of it.
    side = numpy.arange(grid.quads.size)
    free = (grid.across >= 0) & ~grid.border[grid.start] & (grid.valence[grid.start] == 4)
    line = numpy.flatnonzero(free)
    groups = _beside(grid, line)
    cost = quadrics.gathered(groups).best_places(points[groups[0]], HOLD)[1]
    cost += _stretch(quadrics, groups, points[groups[1]] - points[groups[2]])
    cost[grid.border[groups[1]] & grid.border[groups[2]]] = numpy.inf
    gain = numpy.full(len(side), -numpy.inf)
    gain[line] = 2 * worth - cost
    ends = _end_costs(grid, _IRREGULAR * worth)
    for total, stretch in _best_stretches(grid, gain, ends):
        inside, whole = stretch[1:], stretch
        around = _beside(grid, inside)
        yield Change(
            total / (2 * len(inside) + 2),
            around[0],
            points[around[0]],
            numpy.concatenate(around[1:]),
            numpy.tile(numpy.arange(len(inside)), 2),
            numpy.unique(numpy.concatenate((whole, grid.across[whole])) // 4),
            _caps(grid, whole[0], whole[-1]),
            _NOTHING,
        )


def _beside(grid: Grid, line: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    # Where each side of the line starts, with its neighbour on the left and on the right.
    left = grid.start[preceding(line)]
    right = grid.end[following(grid.across[line])]
    return grid.start[line], left, right


def _end_costs(grid: Grid, irregular: float) -> numpy.ndarray:
    costs = [
        irregular * _ENDS.get(valence, _CROWDED_END)
        for valence in range(int(grid.valence.max()) + 1)
    ]
    return numpy.where(grid.border, numpy.inf, numpy.array(costs)[grid.valence])


def _best_stretches(
    grid: Grid, gain: numpy.ndarray, ends: numpy.ndarray
) -> Iterator[tuple[float, numpy.ndarray]]:
    onward = grid.straight_on
    first = numpy.ones(len(onward), dtype=bool)
    first[onward[onward >= 0]] = False
    onward, gains = onward.tolist(), gain.tolist()
    start, end = ends[grid.start].tolist(), ends[grid.end].tolist()
    begins, finishes = grid.start.tolist(), grid.end.tolist()
    for side in numpy.flatnonzero(first).tolist():
        line = [side]
        while onward[line[-1]] >= 0:
            line.append(onward[line[-1]])
        # Every line is there twice, once each way.
        if len(line) < _SHORTEST or begins[side] > finishes[line[-1]]:
            continue
        best, chosen, total, since = 0.0, None, -numpy.inf, 0
        for place in range(1, len(line)):
            begun = -start[line[place - 1]]
            if total < begun:
                total, since = begun, place - 1
            total += gains[line[place]]
            if total - end[line[place]] > best:
                best, chosen = total - end[line[place]], (since, place + 1)
        if chosen is not None:
            yield best, numpy.array(line[slice(*chosen)])


def _caps(grid: Grid, first: int, last: int) -> numpy.ndarray:
    # The two quads at each end become one, with a corner where the line used to go on.
    start, end, across = grid.start, grid.end, grid.across
    return numpy.array(
        [
            (
                end[first],
                start[preceding(first)],
                start[first],
                end[following(across[first])],
            ),
            (
                start[last],
                start[preceding(across[last])],
                end[last],
                end[following(last)],
            ),
        ]
    )


def closed_quads(
    points: numpy.ndarray, grid: Grid, quadrics: Quadrics, worth: float
) -> Iterator[Change]:
    # Only where it takes irregular vertices away.
    for corner in range(2):
        kept, left, gone, right = numpy.roll(grid.quads, -corner, axis=1).T
        extra, border = grid.extra, grid.border
        joined = extra[kept] + extra[gone] + numpy.where(border[kept] | border[gone], 1, 2)
        fewer = _knots(extra[kept], extra[gone], extra[left], extra[right])
        fewer -= _knots(joined, extra[left] - 1, extra[right] - 1)
        free = ~(border[kept] & border[gone]) & ~border[left] & ~border[right]
        free &= (grid.valence[left] > 3) & (grid.valence[right] > 3)
        chosen = numpy.flatnonzero(free & (fewer > 0))
        groups = kept[chosen], gone[chosen]
        near = (points[groups[0]] + points[groups[1]]) / 2
        cost = quadrics.gathered(groups).best_places(near, HOLD)[1]
        gains = worth * (1 + _REGULAR * fewer[chosen]) - cost
        for place in numpy.flatnonzero(gains > 0).tolist():
            one = slice(place, place + 1)
            yield Change(
                gains[place],
                groups[0][one],
                near[one],
                groups[1][one],
                _FIRST,
                chosen[one],
                _NO_QUADS,
                _NOTHING,
            )


def turned_edges(
    points: numpy.ndarray, grid: Grid, quadrics: Quadrics, worth: float
) -> Iterator[Change]:
    # The six corners around two quads can be split in two other ways.
    side = numpy.flatnonzero(grid.across > numpy.arange(grid.quads.size))
    other = grid.across[side]
    start, end = grid.start, grid.end
    outline = numpy.stack(
        (
            start[side],
            end[following(other)],
            start[preceding(other)],
            end[side],
            end[following(side)],
            start[preceding(side)],
        ),
        axis=1,
    )
    extra = grid.extra[outline]
    free = ~grid.border[outline[:, [0, 3]]].any(axis=1)
    free &= (grid.valence[outline[:, [0, 3]]] > 3).all(axis=1)
    for turn in (1, 2):
        fewer = _knots(*extra.T[[0, 3, turn, turn + 3]])
        fewer -= _knots(*(extra.T[[0, 3]] - 1), *(extra.T[[turn, turn + 3]] + 1))
        chosen = numpy.flatnonzero(free & (fewer > 0))
        corners = numpy.roll(outline[chosen], -turn, axis=1)
        middles = (points[corners[:, 0]] + points[corners[:, 3]]) / 2
        cost = quadrics.gathered((outline[chosen, 0], outline[chosen, 3])).loss(middles)
        gains = worth * _REGULAR * fewer[chosen] - cost
        for place in numpy.flatnonzero(gains > 0).tolist():
            around = corners[place]
            yield Change(
                gains[place],
                _NOTHING,
                numpy.zeros((0, 3)),
                _NOTHING,
                _NOTHING,
                numpy.array((side[chosen[place]], other[chosen[place]])) // 4,
                numpy.array((around[:4], around[[3, 4, 5, 0]])),
                outline[chosen[place], [0, 3]],
            )


def _knots(*extra: numpy.ndarray) -> numpy.ndarray:
    return sum(count**2 for count in extra)
