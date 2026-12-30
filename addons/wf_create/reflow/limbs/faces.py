# The quads of a mesh by their sides, to go from one to the next.
from collections.abc import Iterable

import numpy

from ...services.surface_topology import half_edges

Side = tuple[int, int]


class Faces:
    # Which quad lies to the left of each side.
    def __init__(self, quads: numpy.ndarray) -> None:
        self.rows: list[list[int]] = quads.tolist()
        numbers = numpy.repeat(numpy.arange(len(quads)), 4).tolist()
        sides = map(tuple, half_edges(quads).tolist())
        self.left: dict[Side, int] = dict(zip(sides, numbers, strict=True))

    def beside(self, quad: int) -> Iterable[tuple[Side, int | None]]:
        # Each side of a quad as the next one sees it, and that one.
        row = self.rows[quad]
        for corner in range(4):
            side = (row[(corner + 1) % 4], row[corner])
            yield side, self.left.get(side)

    def connected(self, chosen: Iterable[int]) -> list[list[int]]:
        # The connected parts of a set of quads, the largest first.
        waiting, parts = set(chosen), []
        while waiting:
            reached, part = [waiting.pop()], []
            while reached:
                quad = reached.pop()
                part.append(quad)
                for _, other in self.beside(quad):
                    if other in waiting:
                        waiting.discard(other)
                        reached.append(other)
            parts.append(part)
        return sorted(parts, key=len, reverse=True)
