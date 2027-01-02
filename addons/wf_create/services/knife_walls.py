# What a stroke cuts besides the walls it passes over: the inside of a sleeve, and all that still
# holds the two sides together, like the back of a tube that is open at both ends. The cuts are
# compared as the knife sees them, by how far along the stroke they are and how deep.
import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from functools import cached_property

import numpy

from ..core.min_cut import Link, cheapest_cut
from .polylines import Line
from .surface_topology import connected, connected_labels

# In pixels along the stroke: a ring without a gap as wide as this goes all the way along an
# outline, and has no inside as the knife sees it.
_GAP = 30.0
# As a share of the cut in front: a loose thing inside it that is smaller than this is no wall of
# it, and what is larger and not under the stroke is not cut with it.
_SMALL = 0.25
# As a share of the longest cut: something smaller than this that the stroke passes over too, like
# the end of a lace, stays whole unless it holds the two sides together.
_SPECK = 0.1


@dataclass(frozen=True)
class Crossing(Line):
    # By place how far along the stroke it is and how deep.
    seen: numpy.ndarray = field(kw_only=True)
    # A vertex of the mesh on each side of it.
    between: tuple[int, int] = field(kw_only=True)


@dataclass(frozen=True)
class Uncut:
    # A mesh, which of its triangles are cut somewhere, and by vertex the side of the stroke.
    triangles: numpy.ndarray
    cut: numpy.ndarray
    within: numpy.ndarray

    @cached_property
    def piece(self) -> numpy.ndarray:
        # By vertex the piece it is in once the mesh is cut everywhere.
        first, second = self.triangles.ravel(), numpy.roll(self.triangles, -1, axis=1).ravel()
        whole = ~numpy.repeat(self.cut, 3) | (self.within[first] == self.within[second])
        return connected_labels(len(self.within), first[whole], second[whole])


def through_the_walls(
    crossings: Sequence[Crossing], passed: Sequence[int], around: float, uncut: Uncut
) -> list[list[Crossing]]:
    # passed: the ones that the stroke was seen to pass over, each of which comes back with the ones
    # behind it. around: how long the stroke is all the way round.
    if not passed:
        return []
    longest = max(crossings[number].length for number in passed)
    passed = [number for number in passed if crossings[number].length > _SPECK * longest]
    inside = {
        number: [
            behind
            for behind in _inside(crossings, number, around)
            if not _stays_whole(crossings, number, behind, uncut)
        ]
        for number in passed
    }
    hidden = {behind for number in passed for behind in inside[number]}
    groups = {number: [number, *inside[number]] for number in passed if number not in hidden}
    taken = {number for group in groups.values() for number in group}
    under = _under(crossings, passed)
    for leading, group in groups.items():
        rest = _holding(crossings, leading, taken, under, uncut)
        group.extend(rest)
        taken.update(rest)
    return [[crossings[number] for number in group] for group in groups.values()]


def _inside(crossings: Sequence[Crossing], leading: int, around: float) -> list[int]:
    # The ones inside a ring, the nearest first.
    ring = crossings[leading]
    along = numpy.sort(ring.seen[:, 0])
    gaps = numpy.diff(along, append=along[0] + around)
    widest = int(gaps.argmax())
    if not ring.closed or gaps[widest] < _GAP:
        return []
    # The stroke is taken to start where the ring is not.
    start = along[widest] + gaps[widest] / 2
    outline = _from(ring, start, around)
    found = []
    for number, other in enumerate(crossings):
        places = _from(other, start, around)
        if number != leading and _within(places, outline).mean() > 1 / 2:
            found.append((float(places[:, 1].min()), number))
    return [number for _, number in sorted(found)]


def _from(crossing: Crossing, start: float, around: float) -> numpy.ndarray:
    along, deep = crossing.seen.T
    return numpy.stack(((along - start) % around, deep), axis=1)


def _within(places: numpy.ndarray, outline: numpy.ndarray) -> numpy.ndarray:
    # A few of them tell it.
    places = places[:: max(len(places) // 20, 1)]
    (left, up), (right, down) = outline.T, numpy.roll(outline, -1, axis=0).T
    across, height = places[:, 0, None], places[:, 1, None]
    passes = (up > height) != (down > height)
    with numpy.errstate(divide="ignore", invalid="ignore"):
        met = left + (height - up) / (down - up) * (right - left)
    return (passes & (across < met)).sum(axis=1) % 2 == 1


def _stays_whole(crossings: Sequence[Crossing], leading: int, at: int, uncut: Uncut) -> bool:
    # Something small and loose inside, as an eye in a head is.
    if crossings[at].length > _SMALL * crossings[leading].length:
        return False
    pieces = uncut.piece[[crossing.between for crossing in crossings]]
    thing = connected(int(pieces.max()) + 1, pieces.tolist())[pieces[:, 0]]
    return bool(thing[at] != thing[leading])


def _under(crossings: Sequence[Crossing], passed: Sequence[int]) -> set[int]:
    # The ones that are mostly as far along the stroke as what it passes over.
    along = numpy.concatenate([crossings[number].seen[:, 0] for number in passed])
    start, end = along.min(), along.max()
    return {
        number
        for number, crossing in enumerate(crossings)
        if start <= numpy.median(crossing.seen[:, 0]) <= end
    }


def _holding(
    crossings: Sequence[Crossing],
    leading: int,
    taken: Collection[int],
    under: Collection[int],
    uncut: Uncut,
) -> list[int]:
    # What is left to cut before there is no way from one side of the leading one to the other: as
    # little as does it, and nothing when that takes more than the user asked for.
    small = _SMALL * crossings[leading].length
    left = [number for number in range(len(crossings)) if number not in taken]
    links = []
    for number in left:
        length = crossings[number].length
        price = length if number in under or length < small else math.inf
        links.append(Link(*uncut.piece[list(crossings[number].between)].tolist(), price))
    cut = cheapest_cut(links, *uncut.piece[list(crossings[leading].between)].tolist())
    return sorted(
        (left[number] for number in cut or ()),
        key=lambda number: float(crossings[number].seen[:, 1].min()),
    )
