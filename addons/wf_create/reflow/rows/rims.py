# The closed rows of edges round the top of a sheet, one for each depth from where it hangs.
import ctypes
from dataclasses import dataclass

import numpy

from ..native import LIBRARY, THREADS, address, as_indices
from ..quad_mesh import QuadMesh
from .sheets import Sheets

# What a turn by one quad costs, and what each quad of depth does, in edges.
_TURN, _DEEP = 6.0, 0.05
# The part of the depth in which the rows are looked for first.
_UPPER = 0.75
# No quad of the sheet is as deep.
_OUTSIDE = 99


@dataclass(frozen=True)
class Rim:
    cost: float
    way: list[int]
    # The quads that hang from it.
    inside: list[int]


def rims_of(mesh: QuadMesh, sheets: Sheets, sheet: list[int]) -> list[Rim]:
    # Every row in the upper part of the sheet. Where the last depth there has none, also the first
    # one below.
    depths = _depths(sheet, sheets.beside)
    if not depths:
        # The whole mesh is one sheet: there is nothing that it hangs from.
        return []
    deepest = max(depths.values())
    enough = max(1, int(numpy.ceil(_UPPER * deepest)))
    cut = _chain(mesh.quads.tolist(), sheets.beside, depths)
    search = _Search(mesh, depths, cut)
    upper = search.rims(range(1, enough + 1))
    found = [rim for rim in upper if rim.way]
    if not upper[-1].way:
        found += [rim for rim in search.rims(range(enough + 1, deepest + 1)) if rim.way][:1]
    return found


def _depths(sheet: list[int], beside: list[list[int]]) -> dict[int, int]:
    # How many quads each one of the sheet is from its edge, the nearest first.
    inside = set(sheet)
    border = [quad for quad in sheet if any(other not in inside for other in beside[quad])]
    depths = dict.fromkeys(border, 0)
    while border:
        following = []
        for quad in border:
            for other in beside[quad]:
                if other in inside and other not in depths:
                    depths[other] = depths[quad] + 1
                    following.append(other)
        border = following
    return depths


def _chain(
    quads: list[list[int]], beside: list[list[int]], depths: dict[int, int]
) -> numpy.ndarray:
    # The edges between the quads from the deepest one out of the sheet. Every row round it crosses
    # them an odd number of times.
    edges = []
    quad = next(reversed(depths))
    while quad in depths:
        higher = [other for other in beside[quad] if depths.get(other, _OUTSIDE) < depths[quad]]
        out = higher or [other for other in beside[quad] if other not in depths]
        edges.append(sorted(set(quads[quad]) & set(quads[out[0]]))[:2])
        quad = out[0]
    return numpy.array(edges)


class _Search:
    def __init__(self, mesh: QuadMesh, depths: dict[int, int], cut: numpy.ndarray) -> None:
        self._count = len(mesh.points)
        self._quads, self._cut = as_indices(mesh.quads), as_indices(cut)
        sheet = numpy.fromiter(depths, dtype=numpy.int64)
        own = numpy.repeat(numpy.fromiter(depths.values(), dtype=numpy.int32), 4)
        self._depth = numpy.full(self._count, _OUTSIDE, dtype=numpy.int32)
        numpy.minimum.at(self._depth, mesh.quads[sheet].ravel(), own)
        self._open = numpy.zeros(self._count, dtype=numpy.int8)
        self._open[mesh.quads[sheet]] = 1
        self._inside = numpy.zeros(len(mesh.quads), dtype=numpy.int8)
        self._inside[sheet] = 1

    def rims(self, depths: range) -> list[Rim]:
        # The cheapest row that goes no deeper, for each depth. Without a way where there is none.
        if not depths:
            return []
        rims = ctypes.c_void_p(
            LIBRARY.rims_new(
                self._count,
                address(self._open),
                address(self._depth),
                len(self._quads),
                address(self._quads),
                address(self._inside),
                len(self._cut),
                address(self._cut),
                ctypes.c_double(_TURN),
                ctypes.c_double(_DEEP),
                len(depths),
                address(as_indices(depths)),
                THREADS,
            )
        )
        try:
            return [_copied(rims, i) for i in range(len(depths))]
        finally:
            LIBRARY.rims_free(rims)


def _copied(rims: ctypes.c_void_p, number: int) -> Rim:
    sizes = numpy.zeros(2, dtype=numpy.int32)
    cost = LIBRARY.rims_size(rims, number, address(sizes))
    way, inside = (numpy.empty(size, dtype=numpy.int32) for size in sizes)
    LIBRARY.rims_copy(rims, number, address(way), address(inside))
    return Rim(cost, way.tolist(), inside.tolist())
