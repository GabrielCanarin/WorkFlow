# The quads of a band laid again: row after row from its start on, with an opening for each joint,
# columns that end at its top and begin at its bottom, and a block of quads in the middle of a cap.
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy

from .band_ends import EndRow, Stretch
from .blocks import block_over
from .joints import Joint
from .row_heights import Rows, half_turn

# The row of a vertex inside the block of a cap.
IN_BLOCK = -1


class _Thread(NamedTuple):
    # A place of the row being laid. joint: the opening between it and the next one.
    vertex: int
    turn: float
    joint: int | None = None


@dataclass
class _Opening:
    # Its vertices: along the top and the bottom from left to right, down both sides.
    top: list[int] = field(default_factory=list)
    left: list[int] = field(default_factory=list)
    right: list[int] = field(default_factory=list)
    bottom: list[int] = field(default_factory=list)

    def outline(self) -> list[int]:
        return self.top + self.right[:-1] + self.bottom[::-1] + self.left[-2::-1]


@dataclass(frozen=True)
class Woven:
    # Vertices from `free` on are new; the others are those of the mesh.
    free: int
    quads: numpy.ndarray
    # Of each new vertex: the angle, the place of the profile and the row.
    turns: numpy.ndarray
    places: numpy.ndarray
    rows: numpy.ndarray
    # Round the opening of each joint.
    outlines: list[list[int]]
    # The last row that goes round.
    rim: list[int]
    # The row the band ends in, from the vertex on that belongs to the first of the rim.
    stop: EndRow | None


def woven(stretch: Stretch, rows: Rows, joints: Sequence[Joint]) -> Woven | None:
    # None where the openings find no room or the count of the last row does not fit.
    loom = _Loom(len(stretch.region.sheet.mesh.points), rows, joints)
    ring = [
        _Thread(*thread) for thread in zip(stretch.start.vertices, stretch.start.turns, strict=True)
    ]
    for row in range(len(rows.places)):
        ring = loom.opened(ring, row)
        if ring is None:
            return None
        if row + 1 < len(rows.places):
            ring = loom.next_row(ring, row + 1)
    return _ended(loom, stretch, ring)


class _Loom:
    def __init__(self, free: int, rows: Rows, joints: Sequence[Joint]) -> None:
        self.free, self.places, self._joints = free, rows.places, joints
        self.threads: list[tuple[float, float, int]] = []
        self.quads: list[tuple[int, int, int, int]] = []
        self.openings = [_Opening() for _ in joints]

    def new(self, turn: float, place: float, row: int) -> int:
        self.threads.append((turn, place, row))
        return self.free + len(self.threads) - 1

    def opened(self, ring: list[_Thread], row: int) -> list[_Thread] | None:
        # The ring without the threads that end at the joints that begin in this row.
        for number, joint in enumerate(self._joints):
            if joint.first != row:
                continue
            span = _nearest_span(ring, joint)
            if span is None:
                return None
            self.openings[number].top = [ring[at].vertex for at in span]
            ended = set(span[1:-1])
            ring = [
                thread._replace(joint=number) if at == span[0] else thread
                for at, thread in enumerate(ring)
                if at not in ended
            ]
        return ring

    def next_row(self, ring: list[_Thread], row: int) -> list[_Thread]:
        below = [
            thread._replace(vertex=self.new(thread.turn, self.places[row], row)) for thread in ring
        ]
        laid = []
        for at, (thread, new) in enumerate(zip(ring, below, strict=True)):
            after, new_after = ring[(at + 1) % len(ring)], below[(at + 1) % len(ring)]
            if thread.joint is None:
                self.quads.append((thread.vertex, after.vertex, new_after.vertex, new.vertex))
                laid.append(new)
                continue
            opening = self.openings[thread.joint]
            opening.left.append(new.vertex)
            opening.right.append(new_after.vertex)
            if self._joints[thread.joint].last == row:
                laid += self._closed(thread.joint, new, new_after, row)
            else:
                laid.append(new)
        return laid

    def _closed(self, number: int, left: _Thread, right: _Thread, row: int) -> list[_Thread]:
        # The threads that begin at the bottom of an opening.
        count = self._joints[number].bottom
        wide = half_turn(right.turn - left.turn)
        begun = [left._replace(joint=None)]
        for at in range(1, count):
            turn = left.turn + wide * at / count
            begun.append(_Thread(self.new(turn, self.places[row], row), turn))
        self.openings[number].bottom = [thread.vertex for thread in begun] + [right.vertex]
        return begun


def _nearest_span(ring: list[_Thread], joint: Joint) -> list[int] | None:
    # The threads, one after the other, whose middle is nearest to that of the joint.
    count, best, least = len(ring), None, numpy.inf
    if joint.top >= count:
        return None
    for start in range(count):
        span = [(start + step) % count for step in range(joint.top + 1)]
        if any(ring[at].joint is not None for at in span[:-1]):
            continue
        first, last = ring[span[0]].turn, ring[span[-1]].turn
        middle = first + half_turn(last - first) / 2
        # Over half of the circle there is no telling which way round the middle lies.
        off = abs(half_turn(middle - joint.turn)) if joint.top < count / 2 else 9.0
        if off < least:
            best, least = span, off
    return best


def _ended(loom: _Loom, stretch: Stretch, ring: list[_Thread]) -> Woven | None:
    rim, stop = [thread.vertex for thread in ring], stretch.stop
    if stop and len(stop.vertices) == len(rim):
        turns = numpy.array([thread.turn for thread in ring])
        off = [
            numpy.abs(half_turn(numpy.roll(stop.turns, -by) - turns)).sum()
            for by in range(len(rim))
        ]
        stop = stop.rolled(int(numpy.argmin(off)))
    elif stop or len(rim) % 2:
        return None
    else:
        block, inner = block_over(rim, loom.free + len(loom.threads))
        loom.quads += block.tolist()
        loom.threads += [(0.0, stretch.end, IN_BLOCK)] * inner
    quads = numpy.array(loom.quads)
    if stop:
        ends = numpy.arange(loom.free + len(loom.threads))
        ends[rim] = stop.vertices
        quads = ends[quads]
    turns, places, rows = (numpy.array(values) for values in zip(*loom.threads, strict=True))
    outlines = [opening.outline() for opening in loom.openings]
    return Woven(loom.free, quads, turns, places, rows, outlines, rim, stop)
