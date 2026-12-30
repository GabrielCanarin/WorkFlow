# Level rings of quads, one beside the other, from the first to the last: where there are fewer
# columns farther on, those to spare end in a block of quads that lies between the rings.
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import NamedTuple, Self

import numpy

from ..quad_mesh import edges_of

# How often the turns are evened, and how far each goes towards the middle of those beside it.
_ROUNDS, _STEP = 1200, 0.9


class Ending(NamedTuple):
    # A place where columns end: after which ring, where round it, as a share of the circle, and
    # how many pairs of columns.
    ring: int
    turn: float
    pairs: int


class _Thread(NamedTuple):
    # A vertex of the last ring so far. block: the one that lies between it and the next vertex.
    vertex: int
    block: int | None = None


@dataclass(frozen=True)
class RingNet:
    quads: numpy.ndarray
    # Of each vertex: the ring, a broken number in a block, and where round it, as a share of the
    # circle. The first ring has the first vertices.
    rings: numpy.ndarray
    turns: numpy.ndarray
    in_block: numpy.ndarray
    last: list[int]

    def evened(self, held: numpy.ndarray, along: float) -> Self:
        # Every vertex that is not held turned to the middle of those beside it; those in blocks
        # move between the rings too. along: how much a vertex on the next ring weighs against one
        # on the same.
        first, second = edges_of(self.quads).T
        rings, turns, count = self.rings.copy(), self.turns.copy(), len(self.rings)
        weights = numpy.where(rings[first] == rings[second], 1.0, along)
        total = numpy.bincount(first, weights, count) + numpy.bincount(second, weights, count)
        for _ in range(_ROUNDS):
            pull = apart(turns[second], turns[first]) * weights
            moves = numpy.bincount(first, pull, count) - numpy.bincount(second, pull, count)
            turns[~held] += _STEP * (moves / total)[~held]
            if self.in_block.any():
                beside = numpy.bincount(first, rings[second] * weights, count)
                beside += numpy.bincount(second, rings[first] * weights, count)
                rings[self.in_block] = (beside / total)[self.in_block]
        return replace(self, rings=rings, turns=turns)


class _Block:
    # Two of its sides are what ends of a ring, the other two grow with the rings that follow.
    def __init__(self, ending: Ending, ended: Sequence[int]) -> None:
        self.ending, size = ending, ending.pairs
        self.numbers = numpy.empty((size + 1, size + 1), dtype=int)
        self.numbers[:, 0], self.numbers[0] = ended[size::-1], ended[size:]
        self.high = 0

    @property
    def closes_next(self) -> bool:
        return self.high + 1 == self.ending.pairs

    def grow(self, left: int, right: int) -> None:
        self.high += 1
        self.numbers[-1, self.high], self.numbers[self.high, -1] = left, right

    def quads(self) -> numpy.ndarray:
        numbers = self.numbers
        corners = numbers[:-1, 1:], numbers[1:, 1:], numbers[1:, :-1], numbers[:-1, :-1]
        return numpy.stack(corners, axis=2).reshape(-1, 4)


class _Net:
    def __init__(self, endings: Sequence[Ending]) -> None:
        self._endings = endings
        self.blocks: dict[int, _Block] = {}
        self.vertices: list[tuple[float, float, bool]] = []
        self.quads: list[tuple[int, int, int, int]] = []

    def add(self, ring: float, turn: float, in_block: bool = False) -> int:
        self.vertices.append((ring, turn, in_block))
        return len(self.vertices) - 1

    def turn(self, thread: _Thread) -> float:
        return self.vertices[thread.vertex][1]

    def ended(self, threads: list[_Thread], ring: int) -> list[_Thread] | None:
        # The ring without the columns that end after it.
        for number, ending in enumerate(self._endings):
            if ending.ring != ring:
                continue
            count, pairs = len(threads), ending.pairs
            middle = min(
                range(count), key=lambda at: abs(apart(self.turn(threads[at]), ending.turn))
            )
            span = [(middle + step) % count for step in range(-pairs, pairs + 1)]
            if len(set(span)) <= 2 * pairs or any(threads[at].block is not None for at in span):
                return None
            self.blocks[number] = _Block(ending, [threads[at].vertex for at in span])
            gone = set(span[1:-1])
            threads = [
                thread._replace(block=number) if at == span[0] else thread
                for at, thread in enumerate(threads)
                if at not in gone
            ]
        return threads

    def next_ring(self, threads: list[_Thread], ring: int) -> list[_Thread]:
        following = self._following(threads, ring)
        laid = []
        for at, thread in enumerate(threads):
            after = (at + 1) % len(threads)
            new, new_after = following[at], following[after]
            block = None if thread.block is None else self.blocks[thread.block]
            if block is None:
                self.quads.append((thread.vertex, threads[after].vertex, new_after, new))
            else:
                block.grow(new, new_after)
            if new == following[at - 1]:
                continue
            is_closed = block is None or block.high == block.ending.pairs
            laid.append(_Thread(new, None if is_closed else thread.block))
        return laid

    def _following(self, threads: list[_Thread], ring: int) -> list[int]:
        # The vertex after each one; the same for both sides of a block that comes to its end.
        meets = [
            before.block is not None and self.blocks[before.block].closes_next
            for before in (threads[-1], *threads[:-1])
        ]
        following = [
            -1 if met else self.add(ring, self.turn(thread))
            for thread, met in zip(threads, meets, strict=True)
        ]
        for at, met in enumerate(meets):
            if met:
                vertex, first = following[at - 1], self.turn(threads[at - 1])
                middle = first + apart(self.turn(threads[at]), first) / 2
                following[at], self.vertices[vertex] = vertex, (ring, middle, False)
        return following

    def finished(self, last: list[_Thread]) -> RingNet:
        quads = [numpy.array(self.quads)]
        for _, block in sorted(self.blocks.items()):
            size, inner = block.ending.pairs, block.numbers[1:-1, 1:-1]
            for row, column in numpy.ndindex(inner.shape):
                ring = block.ending.ring + (row + 1) * (column + 1) / size
                inner[row, column] = self.add(ring, block.ending.turn, in_block=True)
            quads.append(block.quads())
        rings, turns, in_block = (numpy.array(each) for each in zip(*self.vertices, strict=True))
        last = [thread.vertex for thread in last]
        return RingNet(numpy.concatenate(quads), rings.astype(float), turns, in_block, last)


def apart(turn: numpy.ndarray, other: numpy.ndarray) -> numpy.ndarray:
    # From the other one on, as shares of the circle, the short way round.
    return (turn - other + 0.5) % 1 - 0.5


def ring_net(columns: int, rings: int, endings: Sequence[Ending]) -> RingNet | None:
    # columns: of the first ring. None where two endings would meet.
    net = _Net(endings)
    threads = [_Thread(net.add(0, column / columns)) for column in range(columns)]
    for ring in range(rings + 1):
        threads = net.ended(threads, ring)
        if threads is None:
            return None
        if ring < rings:
            threads = net.next_ring(threads, ring + 1)
    return net.finished(threads)
