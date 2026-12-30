# The closed rows of a mesh that go straight on over regular vertices alone, and what lies between
# them.
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy

from .sheet import Sheet


def even_rings(sheet: Sheet) -> list[list[int]]:
    # Each once, in the order and from the vertex on of its first side.
    grid = sheet.grid
    following, start = grid.straight_on.tolist(), grid.start.tolist()
    seen, rings = [False] * len(start), {}
    for first in range(len(start)):
        ring, side = [], first
        while side >= 0 and not seen[side]:
            seen[side] = True
            ring.append(start[side])
            side = following[side]
        vertices = frozenset(ring)
        if ring and side == first and len(vertices) == len(ring):
            rings.setdefault(vertices, ring)
    return list(rings.values())


@dataclass(frozen=True)
class Patch:
    quads: numpy.ndarray
    # The numbers of the rings round it.
    rings: frozenset[int]


@dataclass(frozen=True)
class Parted:
    # A mesh and what some of its rings leave between them.
    sheet: Sheet
    rings: Sequence[Sequence[int]]

    @cached_property
    def patches(self) -> list[Patch]:
        if not self.rings:
            return []
        labels = self.sheet.parted(self.rings)
        ring_at = numpy.full(len(self.sheet.grid.pairs), -1)
        for number, ring in enumerate(self.rings):
            ring_at[self.sheet.edges_along([ring])] = number
        beside = defaultdict(set)
        on_side = ring_at[self.sheet.grid.edge]
        quads, corners = numpy.nonzero(on_side >= 0)
        for label, ring in zip(
            labels[quads].tolist(), on_side[quads, corners].tolist(), strict=True
        ):
            beside[label].add(ring)
        order = numpy.argsort(labels, kind="stable")
        names, first = numpy.unique(labels[order], return_index=True)
        parts = numpy.split(order, first[1:])
        return [
            Patch(quads, frozenset(beside[label]))
            for label, quads in zip(names.tolist(), parts, strict=True)
        ]

    @cached_property
    def patches_at(self) -> dict[int, list[int]]:
        # By ring the numbers of the patches beside it.
        found = defaultdict(list)
        for number, patch in enumerate(self.patches):
            for ring in patch.rings:
                found[ring].append(number)
        return found

    def holes(self, patch: Patch) -> int:
        # How many a patch of quads has, less than none for one that is closed.
        grid = self.sheet.grid
        vertices = len(numpy.unique(grid.quads[patch.quads]))
        edges = len(numpy.unique(grid.edge[patch.quads]))
        return 1 - (vertices - edges + len(patch.quads))

    def irregular(self, patch: Patch) -> numpy.ndarray:
        # The number of edges at each vertex that has not four.
        valence = self.sheet.grid.valence[numpy.unique(self.sheet.grid.quads[patch.quads])]
        return valence[valence != 4]
