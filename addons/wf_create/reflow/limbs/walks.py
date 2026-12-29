# From the ends of a shape along it: a smooth field rises from each end to the far side, and its
# level loops tell how thick the shape is on the way. Limbs and tubes are stretches of such a walk.
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy

from ..native import THREADS
from .terrain import Terrain, girth

# How many ends are looked for, from how many places spread over the shape, and in quads: how far
# round an end none is farther out.
_MOST_ENDS, _LOOKOUTS, _END_REACH = 24, 24, 6
# In quads: how much of an end the field starts from.
_CAP = 2.0
# The loops start at one in so many of what flows and end below this level.
_FIRST_LEVEL, _LAST_LEVEL, _MOST_LOOPS = 12, 0.97, 400
_SMALLEST_LOOP = 4


@dataclass(frozen=True)
class LevelLoop:
    level: float
    # How far it is from the end, and how long the loop round the shape is.
    way: float
    girth: float
    middle: numpy.ndarray
    # The length of the other loops at the same level.
    beside: float


@dataclass(frozen=True)
class Walk:
    end: int
    field: numpy.ndarray
    loops: list[LevelLoop]

    def stretches(self, goes_on: Callable[[list[LevelLoop]], bool]) -> Iterator[tuple[int, int]]:
        # The first and the last loop of every stretch that `goes_on`: it is asked about the loops
        # from the first one to the one after the last.
        first = 0
        while first < len(self.loops):
            last = first
            while last + 1 < len(self.loops) and goes_on(self.loops[first : last + 2]):
                last += 1
            yield first, last
            first = last + 1


def ends_of(terrain: Terrain, quad: float) -> list[int]:
    # Places farther from everything else than all places round them, the farthest first.
    lookout, away = int(terrain.used[0]), []
    for _ in range(_LOOKOUTS):
        distance = terrain.distances([lookout])
        distance[~numpy.isfinite(distance)] = 0
        away.append(distance)
        lookout = int(numpy.min(away, axis=0).argmax())
    far = numpy.mean(away, axis=0)
    passed, ends = numpy.zeros(len(far), dtype=bool), []
    for place in terrain.used[numpy.argsort(-far[terrain.used])].tolist():
        if passed[place]:
            continue
        if len(ends) >= _MOST_ENDS:
            break
        distance = terrain.distances([place], _END_REACH * quad)
        near = distance < _END_REACH * quad
        if far[place] >= far[near].max() - 1e-9:
            ends.append(place)
            passed |= near
        else:
            passed |= distance < quad
    return ends


def walks(terrain: Terrain, quad: float) -> list[Walk]:
    # From every end of the shape. Nearly all the time goes to the compiled fields.
    ends = ends_of(terrain, quad)
    with ThreadPoolExecutor(THREADS) as pool:
        risen = list(pool.map(lambda end: _risen(terrain, end, quad), ends))
    return [
        Walk(end, field, _loops(terrain, field, flow, quad))
        for end, (field, flow) in zip(ends, risen, strict=True)
    ]


def walk_from(terrain: Terrain, end: int, quad: float) -> Walk:
    field, flow = _risen(terrain, end, quad)
    return Walk(end, field, _loops(terrain, field, flow, quad))


def _risen(terrain: Terrain, end: int, quad: float) -> tuple[numpy.ndarray, float]:
    # The field from 0 at an end to 1 at the place farthest from it, and what flows through it.
    distance = terrain.distances([end])
    reached = numpy.isfinite(distance)
    cap = reached & (distance < _CAP * quad)
    top = int(numpy.where(reached, distance, -1).argmax())
    field = numpy.zeros(len(distance))
    field[top] = 1
    free = reached & ~cap
    free[top] = False
    field = terrain.smooth_field(field, free)
    return field, terrain.outflow(field, cap)


def _loops(terrain: Terrain, field: numpy.ndarray, flow: float, quad: float) -> list[LevelLoop]:
    loops: list[LevelLoop] = []
    way, level = 0.0, flow / _FIRST_LEVEL
    while level < _LAST_LEVEL and len(loops) < _MOST_LOOPS:
        lines = [
            line for line in terrain.level_lines.at(field, level) if len(line) >= _SMALLEST_LOOP
        ]
        if not lines:
            break
        lengths = [girth(line) for line in lines]
        whole, longest = sum(lengths), max(lengths)
        way += quad
        middle = lines[lengths.index(longest)].mean(axis=0)
        loops.append(LevelLoop(level, way, longest, middle, whole - longest))
        # The same flow through a longer loop rises less: the next level is a quad further on.
        level += quad * flow / whole
    return loops
