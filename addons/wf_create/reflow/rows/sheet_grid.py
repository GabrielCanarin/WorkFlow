# The rows and columns of a sheet as they are to lie in its plane: thin beside the free borders,
# the columns falling from the row it hangs from to the hem.
from dataclasses import dataclass
from itertools import pairwise, product

import numpy

from ...services.polylines import length_of, lengths_along, placed

# In quads: the step of the hem while its corners are looked for, and how often it is smoothed.
_STEP, _SMOOTHINGS = 0.1, 6
# A corner of the hem: in quads how far on both sides of it the hem is looked at, and its angle.
_CORNER_REACH, _CORNER = 0.9, 35
# The two corners where the hem begins and ends: sharper, and in quads how far from the row.
_END_CORNER, _FROM_ROW = 45, 2
# In quads: how far another corner is from the ends of the hem.
_FROM_END = 1.6
# The ways to share the columns out among more runs than this would be without number.
_MOST_RUNS = 8
# How wide the first quad beside a free border is, and beside a corner of the hem.
THIN, _BESIDE_CORNER = 0.38, 0.8
# How many quads it takes until they are as wide as the others: down the sheet, along the hem.
NEAR_HEM, _NEAR_CORNER = 5, 4
_MOST_STEPS = 400
_WIDTH_ROUNDS = 20
# Two runs of the hem that lie opposite each other and are as long get as many columns.
_AS_LONG, _UNEVEN = 0.15, 0.5


@dataclass(frozen=True)
class Taper:
    # The width of the first and of the last step, and how many steps they take to reach 1.
    first: float
    last: float
    near: float

    def steps(self, count: int) -> numpy.ndarray:
        at = numpy.arange(count) + 0.5
        from_first = numpy.minimum(1, self.first + (1 - self.first) * at / self.near)
        from_last = numpy.minimum(1, self.last + (1 - self.last) * (count - at) / self.near)
        return from_first * from_last

    def spread(self, length: float, count: int) -> numpy.ndarray:
        along = numpy.concatenate(([0.0], numpy.cumsum(self.steps(count))))
        return length * along / along[-1]

    def wanted(self, length: float, width: float) -> float:
        # How many steps of this width there are in the length, with a part of one.
        for count in range(1, _MOST_STEPS):
            steps = self.steps(count)
            reached = steps.sum() * width
            if reached >= length:
                return count - (reached - length) / width / max(steps[count // 2], 0.3)
        return _MOST_STEPS


def places_at(line: numpy.ndarray, wanted: numpy.ndarray) -> numpy.ndarray:
    return placed(wanted, lengths_along(line), line)


@dataclass(frozen=True)
class Hem:
    # The free border of a sheet: down one side, along the hem, and the other side, also from the
    # row that the sheet hangs from.
    left: numpy.ndarray
    along: numpy.ndarray
    right: numpy.ndarray
    # The places of the corners in the hem, with both of its ends.
    corners: list[int]


def hem_of(edge: numpy.ndarray, ends: numpy.ndarray, quad: float) -> Hem | None:
    # `ends`: where the row that the sheet hangs from meets the edge.
    line = _free_border(edge, ends, quad)
    turns = _turns(line, quad)
    side = numpy.sign(turns.sum()) or 1
    corners = _corners(turns, quad, line)
    sharp = [
        i
        for i in corners
        if turns[i] * side > _END_CORNER
        and min(numpy.linalg.norm(line[i] - line[0]), numpy.linalg.norm(line[i] - line[-1]))
        > _FROM_ROW * quad
    ]
    if len(sharp) < 2:
        return None
    first, last = sharp[0], sharp[-1]
    between = [
        i - first
        for i in corners
        if first < i < last and min(i - first, last - i) * _STEP > _FROM_END
    ]
    hem = line[first : last + 1]
    corners = [0, *between, len(hem) - 1]
    if len(corners) - 1 > _MOST_RUNS:
        return None
    return Hem(line[: first + 1], hem, line[last:][::-1], corners)


def _free_border(edge: numpy.ndarray, ends: numpy.ndarray, quad: float) -> numpy.ndarray:
    # Of the two ways round from one end to the other the one that hangs lower.
    first, last = (int(numpy.argmin(numpy.linalg.norm(edge - end, axis=1))) for end in ends)
    turned = numpy.roll(edge, -first, axis=0)
    count = (last - first) % len(edge)
    one = turned[: count + 1]
    other = numpy.concatenate((turned[count:], turned[:1]))[::-1]
    line = one if one[:, 1].max() > other[:, 1].max() else other
    count = max(3, int(numpy.ceil(lengths_along(line)[-1] / (_STEP * quad))) + 1)
    line = places_at(line, numpy.linspace(0, lengths_along(line)[-1], count))
    for _ in range(_SMOOTHINGS):
        smooth = line.copy()
        smooth[1:-1] = 0.25 * line[:-2] + 0.5 * line[1:-1] + 0.25 * line[2:]
        line = smooth
    return line


def _reach(line: numpy.ndarray, quad: float) -> int:
    step = length_of(line) / (len(line) - 1)
    return max(2, round(_CORNER_REACH * quad / step))


def _turns(line: numpy.ndarray, quad: float) -> numpy.ndarray:
    # By how many degrees the line turns at each place.
    reach = _reach(line, quad)
    turns = numpy.zeros(len(line))
    if len(line) > 2 * reach:
        before = line[reach:-reach] - line[: -2 * reach]
        after = line[2 * reach :] - line[reach:-reach]
        across = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]
        turns[reach:-reach] = numpy.degrees(numpy.arctan2(across, (before * after).sum(axis=1)))
    return turns


def _corners(turns: numpy.ndarray, quad: float, line: numpy.ndarray) -> list[int]:
    # Where it turns most within reach.
    reach, sharp = _reach(line, quad), numpy.abs(turns)
    return [
        i
        for i in range(reach, len(turns) - reach)
        if sharp[i] >= _CORNER
        and sharp[i] >= sharp[max(0, i - reach) : i + reach + 1].max() - 1e-12
    ]


def hem_places(hem: Hem, columns: int) -> numpy.ndarray | None:
    # Where the columns end on the hem, with one on each corner. None when they cannot be shared
    # out.
    runs = [hem.along[one : other + 1] for one, other in pairwise(hem.corners)]
    lengths = numpy.array([length_of(run) for run in runs])
    last = len(runs) - 1
    tapers = [
        Taper(
            THIN if i == 0 else _BESIDE_CORNER, THIN if i == last else _BESIDE_CORNER, _NEAR_CORNER
        )
        for i in range(len(runs))
    ]
    width = lengths.sum() / columns
    for _ in range(_WIDTH_ROUNDS):
        wanted = [
            taper.wanted(length, width) for taper, length in zip(tapers, lengths, strict=True)
        ]
        width *= 1 + 0.6 * (numpy.sum(wanted) / columns - 1)
    counts = _shared_out(columns, wanted, lengths)
    if counts is None:
        return None
    places = [
        places_at(run, taper.spread(length, count))[1 if i else 0 :]
        for i, (run, taper, length, count) in enumerate(
            zip(runs, tapers, lengths, counts, strict=True)
        )
    ]
    return numpy.concatenate(places)


def _shared_out(
    columns: int, wanted: list[float], lengths: numpy.ndarray
) -> tuple[int, ...] | None:
    # As many columns for each run of the hem as it wants, as nearly as their sum allows.
    near = [range(int(numpy.floor(one)) - 1, int(numpy.floor(one)) + 3) for one in wanted]
    best, least = None, numpy.inf
    for counts in product(*near):
        if sum(counts) != columns or min(counts) < 1:
            continue
        cost = sum((count / one - 1) ** 2 for count, one in zip(counts, wanted, strict=True))
        cost += sum(
            _UNEVEN * abs(counts[i] - counts[-1 - i])
            for i in range(len(counts))
            if abs(numpy.log(lengths[i] / lengths[-1 - i])) < _AS_LONG
        )
        if cost < least:
            best, least = counts, cost
    return best


@dataclass(frozen=True)
class SheetGrid:
    # The lines that every wall of the sheet is laid between. `rows`: how far down each row is,
    # from 0 to 1.
    hem: Hem
    bottom: numpy.ndarray
    rows: numpy.ndarray

    def under(self, top: numpy.ndarray) -> numpy.ndarray:
        # A place for each column of each row, the first one on `top`.
        rows, bottom = self.rows, self.bottom
        left, right = (
            places_at(side, rows * length_of(side)) for side in (self.hem.left, self.hem.right)
        )
        on_top, on_bottom = lengths_along(top), lengths_along(bottom)
        on_top, on_bottom = on_top / on_top[-1], on_bottom / on_bottom[-1]
        grid = numpy.zeros((len(rows), len(top), 2))
        for i, down in enumerate(rows):
            along = ((1 - down) * on_top + down * on_bottom)[:, None]
            grid[i] = (
                (1 - down) * top
                + down * bottom
                + ((1 - along) * left[i] + along * right[i])
                - (
                    (1 - along) * ((1 - down) * top[0] + down * bottom[0])
                    + along * ((1 - down) * top[-1] + down * bottom[-1])
                )
            )
        grid[-1] = bottom
        self._fade_corners(grid)
        return grid

    @staticmethod
    def _fade_corners(grid: numpy.ndarray) -> None:
        # The corners of the hem go out of the rows little by little, from the bottom up.
        last = len(grid) - 1
        for i in range(1, last):
            row = grid[i]
            share = min(1, 0.25 * (last - i))
            for _ in range(3 * (last - i)):
                row[1:-1] += 0.5 * (0.5 * (row[2:] + row[:-2]) - row[1:-1]) * share
