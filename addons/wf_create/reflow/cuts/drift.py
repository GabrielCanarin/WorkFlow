# Two rows of vertices along one cut run apart where one of them is more crowded. Here it is found
# where two vertices more, or two fewer, keep one beside the other.
from dataclasses import dataclass

import numpy

# What a column that opens or closes costs: as much as so many vertices that are one vertex away
# from the ones they belong to.
_COLUMN = 8.0
# How many places there are for each vertex, and how many ways to turn one ring against the other.
_FINE, _TURNS = 2, 9


@dataclass(frozen=True)
class Change:
    # How far along the cut it is, and whether there are two more or two fewer from there on.
    along: float
    wider: bool
    # One more or fewer on each side of the mirror.
    on_mirror: bool = False


@dataclass(frozen=True)
class Stretch:
    # Which part of the cut is looked at, and whether the mirror is at its ends.
    start: float
    end: float
    from_mirror: bool = False
    to_mirror: bool = False


def changes(
    own: numpy.ndarray, goal: numpy.ndarray, stretch: Stretch, around: float | None = None
) -> list[Change]:
    # own, goal: how far along the cut the vertices are, and those they are to be beside. around:
    # how long the cut is where it is a ring. The first one of them may be beside any of the others
    # there, unless a mirror says which.
    count = _FINE * max(len(own), len(goal), 1)
    along = numpy.linspace(stretch.start, stretch.end, count + 1)
    there, here = _counted(goal, along, around), _counted(own, along, around)
    drift = there - here
    weight = numpy.gradient(there + here) / 2
    fixed = around is None or stretch.from_mirror
    turns = (0.0,) if fixed else numpy.linspace(-1, 1, _TURNS)
    found = [_followed(drift - drift[0] - turn, weight, stretch) for turn in turns]
    level = min(found, key=lambda each: each[0])[1]
    made = [
        Change(float(along[at : at + 2].mean()), bool(level[at + 1] > level[at]))
        for at in numpy.flatnonzero(numpy.diff(level)).tolist()
    ]
    first, last = int(level[0]), round(drift[-1] - drift[0]) - int(level[-1])
    if first:
        made.insert(0, Change(stretch.start, first > 0, on_mirror=True))
    if last:
        made.append(Change(stretch.end, last > 0, on_mirror=True))
    return made


def _counted(places: numpy.ndarray, along: numpy.ndarray, around: float | None) -> numpy.ndarray:
    # How many of them come before each place.
    places = numpy.sort(places)
    if around is not None:
        places = numpy.concatenate((places - around, places, places + around))
    return numpy.interp(along, places, numpy.arange(len(places), dtype=float))


def _followed(
    drift: numpy.ndarray, weight: numpy.ndarray, stretch: Stretch
) -> tuple[float, numpy.ndarray]:
    # The steps of two that stay closest to the drift, each of which has its price (Viterbi 1967),
    # and what they cost. At a mirror there may be one of one.
    low, final = int(numpy.floor(drift.min())) - 2, round(float(drift[-1] - drift[0]))
    low = min(low, final - 2, -2)
    levels = numpy.arange(low, max(int(numpy.ceil(drift.max())), final, 0) + 3)
    price = numpy.full(len(levels), numpy.inf)
    for level in (-1, 0, 1) if stretch.from_mirror else (0,):
        price[level - low] = _COLUMN / 2 * abs(level)
    came = numpy.zeros((len(drift), len(levels)), dtype=int)
    for at in range(len(drift)):
        if at:
            ways = numpy.full((3, len(levels)), numpy.inf)
            ways[0] = price
            ways[1, 2:] = price[:-2] + _COLUMN
            ways[2, :-2] = price[2:] + _COLUMN
            came[at] = ways.argmin(axis=0)
            price = ways.min(axis=0)
        price = price + weight[at] * (drift[at] - levels) ** 2
    ends = {final: 0.0}
    if stretch.to_mirror:
        ends |= {final - 1: _COLUMN / 2, final + 1: _COLUMN / 2}
    last = min(ends, key=lambda level: price[level - low] + ends[level])
    level = numpy.empty(len(drift), dtype=int)
    level[-1] = last
    for at in range(len(drift) - 1, 0, -1):
        level[at - 1] = level[at] + (0, -2, 2)[came[at, level[at] - low]]
    return float(price[last - low] + ends[last]), level
