# The best closed row of vertices between a band and what lies beyond it: straight, over regular
# vertices, close to the band and once round.
import ctypes
from collections.abc import Iterable
from typing import NamedTuple

import numpy

from ..native import LIBRARY, address, as_doubles, as_indices
from ..vectors import soft_unit
from .sheet import Sheet


class _Price(NamedTuple):
    # Of an edge, of a turn away from straight on and of a step away from the band.
    edge: float
    turn: float
    deep: float


_WHOLE, _ROUND_JOINT = _Price(0.15, 2.5, 0.012), _Price(1.0, 2.5, 0.12)

Edge = frozenset[int]


class Centre(NamedTuple):
    # Of what the row goes round.
    place: numpy.ndarray
    way: numpy.ndarray


def closed_row(
    sheet: Sheet, inside: numpy.ndarray, near: numpy.ndarray, centre: Centre | None
) -> list[int] | None:
    # inside: whether each quad is of the band. near: the quads the row may run through, in order.
    # centre: of a row round the whole band.
    steps = _Steps(sheet, inside, near)
    crossed = _over_half_plane(sheet, near, centre) if centre else steps.way_out()
    used = numpy.union1d(near, sheet.around(near, numpy.ones(len(inside), dtype=bool)))
    ways = [way for edge in crossed for way in (tuple(edge), tuple(edge)[::-1])]
    return _cheapest(sheet, used, steps.depths(), ways, _WHOLE if centre else _ROUND_JOINT)


class _Steps:
    # How many quads each of those near is away from the band.
    def __init__(self, sheet: Sheet, inside: numpy.ndarray, near: numpy.ndarray) -> None:
        self._sheet, self._inside, self._near = sheet, inside, near
        self._quads, self._beside = sheet.mesh.quads, sheet.beside
        self._is_near = numpy.zeros(len(inside), dtype=bool)
        self._is_near[near] = True
        self._away, self._before = self._walked()

    def _walked(self) -> tuple[dict[int, int], dict[int, int]]:
        # By quad: how far it is, and the one it was reached from.
        beside = dict(zip(self._near.tolist(), self._beside[self._near].tolist(), strict=True))
        touching = ((self._beside[self._near] >= 0) & self._inside[self._beside[self._near]]).any(
            axis=1
        )
        front = self._near[touching].tolist()
        away, before = dict.fromkeys(front, 0), {}
        while front:
            after = []
            for quad in front:
                for other in beside[quad]:
                    if other in beside and other not in away:
                        away[other], before[other] = away[quad] + 1, quad
                        after.append(other)
            front = after
        return away, before

    def depths(self) -> numpy.ndarray:
        # Of each vertex, -1 where the row may not go.
        quads, away = (
            numpy.array(list(values), dtype=int) for values in (self._away, self._away.values())
        )
        far = len(self._away) + 1
        depths = numpy.full(len(self._sheet.mesh.points), far)
        numpy.minimum.at(depths, self._quads[quads].ravel(), numpy.repeat(away, 4))
        beside = self._beside[quads]
        band = (beside >= 0) & self._inside[beside] & ~self._is_near[beside]
        for ends in (self._quads[quads], numpy.roll(self._quads[quads], -1, axis=1)):
            depths[ends[band]] = 0
        return numpy.where(depths == far, -1, depths)

    def way_out(self) -> set[Edge]:
        # The edges between the quads on the shortest way from beyond to the band: a closed row
        # round what stands there crosses it.
        beyond = [quad for quad in self._away if self._side_to(quad, out=True) is not None]
        quad = min(beyond, key=self._away.get) if beyond else max(self._away, key=self._away.get)
        sides = [self._side_to(quad, out=True)]
        while quad in self._before:
            sides.append(self._side_between(quad, self._before[quad]))
            quad = self._before[quad]
        return {side for side in (*sides, self._side_to(quad, out=False)) if side}

    def _side_to(self, quad: int, *, out: bool) -> Edge | None:
        for other in self._beside[quad].tolist():
            if other >= 0 and (
                not self._inside[other] and not self._is_near[other] if out else self._inside[other]
            ):
                return self._side_between(quad, other)
        return None

    def _side_between(self, quad: int, other: int) -> Edge:
        corner = self._beside[quad].tolist().index(other)
        corners = self._quads[quad].tolist()
        return frozenset((corners[corner], corners[(corner + 1) % 4]))


def _over_half_plane(sheet: Sheet, near: numpy.ndarray, centre: Centre) -> set[Edge]:
    # The edges that cross a half plane from the middle outwards: a row that goes once round
    # crosses it once in all.
    first = sheet.middles[near[0]] - centre.place
    out = soft_unit(first - (first @ centre.way) * centre.way)
    beside = numpy.cross(centre.way, out)
    from_centre = sheet.mesh.points - centre.place
    away, over = from_centre @ out, from_centre @ beside
    start = sheet.mesh.quads[near]
    end = numpy.roll(start, -1, axis=1)
    side = away[start] * over[end] - away[end] * over[start]
    meets = numpy.where(over[end] > over[start], side > 0, side < 0)
    crossing = ((over[start] > 0) != (over[end] > 0)) & meets
    pairs = zip(start[crossing].tolist(), end[crossing].tolist(), strict=True)
    return {frozenset(pair) for pair in pairs}


def _cheapest(
    sheet: Sheet,
    quads: numpy.ndarray,
    depths: numpy.ndarray,
    starts: Iterable[tuple[int, int]],
    price: _Price,
) -> list[int] | None:
    # starts: the edges the row crosses once in all, both ways.
    starts = as_indices(numpy.array(starts, dtype=int).reshape(-1, 2))
    crossed, used = as_indices(starts[::2]), as_indices(sheet.mesh.quads[quads])
    row, cost = numpy.empty(len(depths), dtype=numpy.int32), ctypes.c_double()
    length = LIBRARY.tubes_closed_row(
        len(used),
        address(used),
        len(depths),
        address(as_indices(depths)),
        address(as_doubles(numpy.abs(sheet.grid.valence - 4))),
        len(starts),
        address(starts),
        len(crossed),
        address(crossed),
        address(as_doubles(numpy.array(price))),
        ctypes.byref(cost),
        address(row),
    )
    return row[:length].tolist() if length else None
