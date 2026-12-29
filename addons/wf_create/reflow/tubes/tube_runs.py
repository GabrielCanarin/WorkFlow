# The stretches of a mesh that are tubes: closed rings one after the other, with vertices between
# them that have not four edges.
from collections.abc import Iterator
from dataclasses import dataclass

import numpy

from .even_rings import Parted, Patch, even_rings
from .sheet import Sheet

# The most edges a ring of a tube has, and how far it reaches from its middle, in quads for each
# edge.
_MOST_EDGES, _REACH = 40, 0.325
# How long a run is, by its width, and the largest share of the mesh it may be.
_LEAST_LONG, _MOST_SHARE = 2, 0.12

Place = tuple[float, ...]


@dataclass(frozen=True)
class TubeRun:
    quads: numpy.ndarray
    # The rings at both ends, the one with more edges first.
    first: list[int]
    last: list[int]


def tube_runs(sheet: Sheet, quad: float, barred: set[Place]) -> Iterator[TubeRun]:
    # Those that are not even yet. barred: the places of vertices no run may have.
    rings = [ring for ring in even_rings(sheet) if _is_round(sheet.mesh.points[ring], quad)]
    parted = Parted(sheet, rings)
    left = {
        number
        for number, patch in enumerate(parted.patches)
        if _is_sleeve(parted, patch) and not _has_any(sheet, patch, barred)
    }
    while left:
        run = _run_from(parted, min(left), left)
        if run is not None and _is_worth(sheet, run):
            yield run


def _is_round(places: numpy.ndarray, quad: float) -> bool:
    away = numpy.linalg.norm(places - places.mean(axis=0), axis=1).max()
    return len(places) <= _MOST_EDGES and away < _REACH * len(places) * quad


def _is_sleeve(parted: Parted, patch: Patch) -> bool:
    if len(patch.rings) != 2 or parted.holes(patch) != 1:
        return False
    one, other = (len(parted.rings[ring]) for ring in patch.rings)
    return (one - other) % 2 == 0


def _has_any(sheet: Sheet, patch: Patch, barred: set[Place]) -> bool:
    places = sheet.mesh.points[numpy.unique(sheet.mesh.quads[patch.quads])] if barred else []
    return any(tuple(place) in barred for place in map(numpy.ndarray.tolist, places))


def _run_from(parted: Parted, start: int, left: set[int]) -> TubeRun | None:
    # The sleeves that follow each other to both sides of this one; they are no longer left.
    left.remove(start)
    numbers, ends = [start], sorted(parted.patches[start].rings)
    for side in (0, 1):
        while beyond := [number for number in parted.patches_at[ends[side]] if number in left]:
            left.remove(beyond[0])
            numbers.append(beyond[0])
            (ends[side],) = parted.patches[beyond[0]].rings - {ends[side]}
    if ends[0] == ends[1]:
        return None
    quads = numpy.concatenate([parted.patches[number].quads for number in numbers])
    first, last = (parted.rings[end] for end in ends)
    if len(last) > len(first):
        first, last = last, first
    return TubeRun(quads, first, last)


def _is_worth(sheet: Sheet, run: TubeRun) -> bool:
    vertices = numpy.unique(sheet.mesh.quads[run.quads])
    irregular = (sheet.grid.valence[vertices] != 4).sum()
    # Where the count of the columns changes two are needed.
    if irregular <= (2 if len(run.first) != len(run.last) else 0):
        return False
    first, last = (sheet.mesh.points[ring] for ring in (run.first, run.last))
    wide = 2 * numpy.linalg.norm(first - first.mean(axis=0), axis=1).mean()
    long = numpy.linalg.norm(first.mean(axis=0) - last.mean(axis=0))
    return long >= _LEAST_LONG * wide and len(run.quads) <= _MOST_SHARE * len(sheet.mesh.quads)
