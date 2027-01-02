# What a stroke cuts behind the wall it passes over: the inside of a sleeve, or the back of a tube
# that is open at both ends. The cuts are compared as the knife sees them, by how far along the
# stroke they are and how deep.
import itertools
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property

import numpy

from .polylines import Line
from .surface_topology import connected, connected_labels

# In pixels along the stroke: a ring without a gap as wide as this goes all the way along an
# outline, and has no inside as the knife sees it.
_GAP = 30.0
# As a share of the ring around it: a loose thing that is smaller than this is no wall of it.
_SMALL = 0.25
# The share of their way along the stroke that two walls of one tube have in common.
_ALIKE = 0.5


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
    for leading, group in groups.items():
        back = _wall_behind(crossings, leading, group, taken, uncut)
        group.extend(back)
        taken.update(back)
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


def _wall_behind(
    crossings: Sequence[Crossing],
    leading: int,
    group: Sequence[int],
    taken: set[int],
    uncut: Uncut,
) -> list[int]:
    # Where the ones in front leave a way round, the nearest one that takes away the last of them.
    # It is as wide as the one in front: a hand on a hip does not take the hip along.
    others = [
        at
        for at, other in enumerate(crossings)
        if at not in taken and _shared(crossings[leading], other) > _ALIKE
    ]
    if not others or _divides(crossings, leading, group, uncut):
        return []
    others.sort(key=lambda at: float(crossings[at].seen[:, 1].min()))
    found = (at for at in others if _divides(crossings, leading, [*group, at], uncut))
    return list(itertools.islice(found, 1))


def _divides(
    crossings: Sequence[Crossing], leading: int, group: Sequence[int], uncut: Uncut
) -> bool:
    # Whether there is no way left from one side of it to the other.
    pieces = uncut.piece[[crossing.between for crossing in crossings]]
    left = [pair for at, pair in enumerate(pieces.tolist()) if at not in group]
    label = connected(int(pieces.max()) + 1, left)
    one, other = pieces[leading]
    return bool(label[one] != label[other])


def _shared(one: Crossing, other: Crossing) -> float:
    first, last = numpy.transpose(
        [(each.seen[:, 0].min(), each.seen[:, 0].max()) for each in (one, other)]
    )
    return float((last.min() - first.max()) / max(last.max() - first.min(), 1e-9))
