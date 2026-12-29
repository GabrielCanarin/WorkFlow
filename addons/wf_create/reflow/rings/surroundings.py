# A new net and all that lies round it evened as one system: every quad asks for a near square of
# one size, every row to run on straight, the outermost points to stay, and one ring to lie on the
# line of the form.
import ctypes
from dataclasses import dataclass

import numpy

from ...services.surface_topology import half_edges
from ..native import LIBRARY, NearestPlaces, address, as_doubles, as_indices
from ..quad_mesh import edges_of

# How much a straight row counts against the side of a quad, and an edge that leaves the middle
# plane squarely.
_ROW, _LEAVING = 1.2, 2.5
_BEND = (1.0, -2.0, 1.0)
_LEAST = 1e-6
# How much the sides of a quad go to the size asked for, from 0 to 1.
_EVENNESS = 0.55

_INTEGER, _NUMBER, _ARRAY = ctypes.c_int, ctypes.c_double, ctypes.c_void_p


class _Net(ctypes.Structure):
    # As in retopology_engine/native/rings_surroundings.cpp.
    _fields_ = (
        ("quad_count", _INTEGER),
        ("quads", _ARRAY),
        ("count", _INTEGER),
        ("moving", _ARRAY),
        ("starts", _ARRAY),
        ("ends", _ARRAY),
        ("sides", _ARRAY),
        ("row_count", _INTEGER),
        ("rows", _ARRAY),
        ("rows_moving", _ARRAY),
        ("row_weight", _NUMBER),
        ("stay", _ARRAY),
        ("home", _ARRAY),
        ("ring_count", _INTEGER),
        ("ring", _ARRAY),
        ("ring_moving", _ARRAY),
        ("ring_weights", _ARRAY),
        ("line_count", _INTEGER),
        ("line", _ARRAY),
        ("ways", _ARRAY),
        ("leaving_count", _INTEGER),
        ("leaving", _ARRAY),
        ("leaving_from", _ARRAY),
        ("leaving_to", _ARRAY),
        ("leaving_weight", _NUMBER),
        ("inverse", _ARRAY),
        ("beside_count", _INTEGER),
        ("beside", _ARRAY),
        ("inverse_beside", _ARRAY),
        ("middle_count", _INTEGER),
        ("middle", _ARRAY),
        ("to_middle", _ARRAY),
        ("mirror", _NUMBER),
        ("kept", _ARRAY),
        ("lies", _ARRAY),
    )


@dataclass(frozen=True)
class Movable:
    # What may move of a mesh: these quads, the points of them that are free, how much each point
    # keeps to its place, and those that stay on the plane between both sides at this x.
    points: numpy.ndarray
    quads: numpy.ndarray
    free: numpy.ndarray
    stay: numpy.ndarray
    middle: numpy.ndarray | None
    mirror: float | None


@dataclass(frozen=True)
class RingLine:
    # The points of the ring, how much each is drawn, and the closed line with its ways.
    points: numpy.ndarray
    weights: numpy.ndarray
    line: numpy.ndarray
    ways: numpy.ndarray


@dataclass(frozen=True)
class Wanted:
    # The length of a side, and for each quad the way it is to lie and how much it keeps to it.
    side: float
    lies: numpy.ndarray
    kept: numpy.ndarray


def straight_rows(quads: numpy.ndarray) -> numpy.ndarray:
    # Both rows through every point with four quads round it: the point before, itself and the one
    # after.
    points = quads.ravel()
    ahead, back = (numpy.roll(quads, way, axis=1).ravel() for way in (-1, 1))
    _, first, counts = numpy.unique(points, return_index=True, return_counts=True)
    order = numpy.argsort(points, kind="stable")
    regular = counts == 4
    corners = order[(numpy.cumsum(counts) - counts)[regular][:, None] + numpy.arange(4)]
    corners = corners[numpy.argsort(first[regular])]
    ahead, back = ahead[corners], back[corners]
    # From one neighbour to the next round the point.
    round_, whole = [ahead[:, 0]], numpy.ones(len(corners), dtype=bool)
    for _ in range(4):
        same = ahead == round_[-1][:, None]
        whole &= same.any(axis=1)
        round_.append(back[numpy.arange(len(corners)), same.argmax(axis=1)])
    whole &= (round_[4] == round_[0]) & (round_[2] != round_[0])
    middle = points[corners[:, 0]]
    rows = ((round_[0], middle, round_[2]), (round_[1], middle, round_[3]))
    return numpy.stack([numpy.stack(row, axis=1) for row in rows], axis=1)[whole].reshape(-1, 3)


class Surroundings:
    def __init__(self, movable: Movable) -> None:
        self._mirror, self._quads = movable.mirror or 0, movable.quads
        self._moving = numpy.flatnonzero(movable.free)
        self._home = movable.points[self._moving]
        self._number = numpy.full(len(movable.free), -1)
        self._number[self._moving] = numpy.arange(len(self._moving))
        self._stay = movable.stay[self._moving]
        on_middle = numpy.zeros(len(movable.free), dtype=bool)
        if movable.middle is not None:
            on_middle = movable.middle & movable.free
        self._middle = self._number[on_middle]
        self._beside = numpy.setdiff1d(numpy.arange(len(self._moving)), self._middle)
        self._sides = half_edges(movable.quads)
        rows = straight_rows(movable.quads)
        self._rows = rows[(self._number[rows] >= 0).any(axis=1)]
        edges = edges_of(movable.quads)
        starts, ends = on_middle[edges].T
        # From the middle plane outwards.
        leaving = numpy.where(starts[:, None], edges, edges[:, ::-1])
        self._leaving = leaving[starts != ends]
        self._system, self._beside_system = self._systems()

    def _systems(self) -> tuple[numpy.ndarray, numpy.ndarray]:
        # What every quad, row and edge asks of the points, without what holds each one in its
        # place. The second one is without the edges that leave the middle plane.
        count = len(self._moving)
        system = numpy.zeros((count, count))
        flat = system.reshape(-1)

        def add(first: numpy.ndarray, second: numpy.ndarray, value: float) -> None:
            chosen = (first >= 0) & (second >= 0)
            numpy.add.at(flat, first[chosen] * count + second[chosen], value)

        starts, ends = self._number[self._sides].T
        for first, second in ((starts, ends), (ends, starts)):
            add(first, first, 1.0)
            add(first, second, -1.0)
        rows = self._number[self._rows].T
        for first, one in zip(rows, _BEND, strict=True):
            for second, other in zip(rows, _BEND, strict=True):
                add(first, second, _ROW * one * other)
        beside = system.copy()
        starts, ends = self._number[self._leaving].T
        add(starts, starts, _LEAVING)
        add(ends, ends, _LEAVING)
        add(starts, ends, -_LEAVING)
        add(ends, starts, -_LEAVING)
        return system, beside

    def evening(self, ring: RingLine) -> "Evening":
        # With one ring drawn to its line.
        numbers = self._number[ring.points]
        moves = numbers >= 0
        held = self._stay.copy()
        numpy.add.at(held, numbers[moves], ring.weights[moves])
        every, beside = numpy.arange(len(held)), self._beside
        system, without = self._system.copy(), self._beside_system
        system[every, every] += held + _LEAST
        inverse_beside = numpy.zeros((1, 1))
        if len(self._middle):
            without = without[numpy.ix_(beside, beside)]
            without[numpy.diag_indices(len(beside))] += (held + _LEAST)[beside]
            inverse_beside = numpy.linalg.inv(without)
        starts, ends = self._number[self._sides].T
        leaving_from, leaving_to = self._number[self._leaving].T
        return Evening(
            {
                "quads": as_indices(self._quads),
                "moving": as_indices(self._moving),
                "starts": as_indices(starts),
                "ends": as_indices(ends),
                "sides": as_indices(self._sides),
                "rows": as_indices(self._rows),
                "rows_moving": as_indices(self._number[self._rows]),
                "stay": as_doubles(self._stay),
                "home": as_doubles(self._home),
                "ring": as_indices(ring.points[moves]),
                "ring_moving": as_indices(numbers[moves]),
                "ring_weights": as_doubles(ring.weights[moves]),
                "line": as_doubles(ring.line),
                "ways": as_doubles(ring.ways),
                "leaving": as_indices(self._leaving),
                "leaving_from": as_indices(leaving_from),
                "leaving_to": as_indices(leaving_to),
                "inverse": as_doubles(numpy.linalg.inv(system)),
                "beside": as_indices(beside),
                "inverse_beside": as_doubles(inverse_beside),
                "middle": as_indices(self._middle),
                "to_middle": as_doubles(self._beside_system[numpy.ix_(beside, self._middle)]),
            },
            self._mirror,
        )


# The arrays whose length the compiled evening has to know.
_COUNTED = {
    "quads": "quad_count",
    "moving": "count",
    "rows": "row_count",
    "ring": "ring_count",
    "line": "line_count",
    "leaving": "leaving_count",
    "beside": "beside_count",
    "middle": "middle_count",
}


class Evening:
    def __init__(self, arrays: dict[str, numpy.ndarray], mirror: float) -> None:
        # The compiled evening reads the arrays where they are.
        self._arrays, self._mirror = arrays, mirror

    def evened(
        self, points: numpy.ndarray, ground: NearestPlaces, rounds: int, wanted: Wanted
    ) -> numpy.ndarray:
        arrays = self._arrays | {"kept": as_doubles(wanted.kept), "lies": as_doubles(wanted.lies)}
        net = _Net(row_weight=_ROW, leaving_weight=_LEAVING, mirror=self._mirror)
        for name, array in arrays.items():
            setattr(net, name, address(array))
        for name, count in _COUNTED.items():
            setattr(net, count, len(arrays[name]))
        evened = numpy.array(points, dtype=float, order="C")
        LIBRARY.rings_surroundings_evened(
            ground.tree,
            address(evened),
            ctypes.byref(net),
            rounds,
            ctypes.c_double(wanted.side),
            ctypes.c_double(_EVENNESS),
        )
        return evened
