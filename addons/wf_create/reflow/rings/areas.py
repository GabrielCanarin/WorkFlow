# Openings with straight sides, grown side by side from the middle of a form, so that the rows
# outside are met by whole rows.
from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass

import numpy

from ...services.surface_topology import outline_of
from ..limbs.faces import Faces, Side

_MOST_AREAS = 700


@dataclass(frozen=True)
class Area:
    quads: frozenset[int]
    loop: list[int]
    # How many quads outside meet at each point of the loop: more than two at a corner.
    outside: list[int]

    def sides(self) -> Iterator[list[Side]]:
        # From one corner to the next.
        corners = [at for at, count in enumerate(self.outside) if count > 2]
        count = len(self.loop)
        for start, end in zip(corners, corners[1:] + corners[:1], strict=True):
            stop = end if end > start else end + count
            yield [
                (self.loop[at % count], self.loop[(at + 1) % count]) for at in range(start, stop)
            ]


class Areas:
    def __init__(self, faces: Faces, points: int, allowed: numpy.ndarray) -> None:
        # points: how many the mesh has. allowed: which quads may be taken.
        self._faces, self._allowed = faces, allowed.tolist()
        self._around: list[list[int]] = [[] for _ in range(points)]
        for quad, row in enumerate(faces.rows):
            for point in row:
                self._around[point].append(quad)
        self.open_points = {
            point for side in faces.left if side[::-1] not in faces.left for point in side
        }

    def grown_from(self, start: Iterable[int]) -> list[Area]:
        first = self._closed(frozenset(start), start)
        waiting, seen, found = deque([first]), {first}, []
        while waiting and len(found) < _MOST_AREAS:
            area = self._area(waiting.popleft())
            if area is None:
                continue
            found.append(area)
            for side in area.sides():
                wider = self._with_the_row_beside(area, side)
                if wider is not None and wider not in seen:
                    seen.add(wider)
                    waiting.append(wider)
        return found

    def _area(self, quads: frozenset[int] | None) -> Area | None:
        # None where the edge is not one closed walk, or runs along an open border.
        if quads is None:
            return None
        loop = outline_of([self._faces.rows[quad] for quad in quads])
        if loop is None or not self.open_points.isdisjoint(loop):
            return None
        outside = [sum(quad not in quads for quad in self._around[point]) for point in loop]
        return Area(quads, loop, outside)

    def _with_the_row_beside(self, area: Area, side: Sequence[Side]) -> frozenset[int] | None:
        beside = [self._faces.left.get((end, start)) for start, end in side]
        if any(quad is None or not self._allowed[quad] for quad in beside):
            return None
        return self._closed(area.quads | set(beside), beside)

    def _closed(self, quads: frozenset[int], added: Iterable[int]) -> frozenset[int] | None:
        # Without inner corners, or None where one cannot be filled. Only the quads that were added
        # last can have made one.
        filled, waiting = set(quads), list(added)
        while waiting:
            for point in self._faces.rows[waiting.pop()]:
                outside = [quad for quad in self._around[point] if quad not in filled]
                if len(outside) != 1:
                    continue
                if not self._allowed[outside[0]]:
                    return None
                filled.add(outside[0])
                waiting.append(outside[0])
        return frozenset(filled)
