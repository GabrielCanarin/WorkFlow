# Which quads of a mesh lie on a band, and the closed rows where the band meets everything else.
from collections.abc import Iterator
from dataclasses import dataclass

import numpy

from ...services.surface_topology import connected_labels
from ..guides.stretches import stretches
from .closed_rows import Centre, closed_row
from .profiles import Placed, Profile
from .sheet import Sheet

# In quads: how far a quad may lie from the profile, and one in a small dent, or in a burr, that the
# rows ride over. Such a patch has fewer quads than so many.
_ON, _IN_DENT, _DENT = 0.8, 2.2, 80
# How many rings of quads beyond the band its last row may run through, and before it.
_BEYOND, _BEFORE = 7, 8
# In how many of the 24 parts of the circle an opening is that goes all round, and how close to the
# axis the quads round it may lie, as a share of the usual distance.
_PARTS, _ALL_ROUND, _INMOST = 24, 22, 0.6
# In degrees: what takes up more of the circle winds round the body. A row round a joint has at
# least so many edges.
_WINDING, _SHORTEST_ROW = 75, 8
# How often a band is cut short before it is given up, and how many places round what is in the way
# go with it.
_CUTS, _SPARE = 12, 2


@dataclass(frozen=True)
class Opening:
    # Whether it goes all round the axis, or only round something that stands on the band.
    whole: bool
    # In degrees, how much of the circle it takes up.
    span: float
    # The first and the last place of the profile beside it.
    places: tuple[int, int]
    # The quads beyond it that touch the band.
    beside: numpy.ndarray
    # The best closed row of vertices round it, where there is one.
    row: list[int] | None

    def is_joint(self) -> bool:
        return (
            not self.whole
            and self.span <= _WINDING
            and self.row is not None
            and len(self.row) >= _SHORTEST_ROW
        )


@dataclass(frozen=True)
class Region:
    band: Profile
    sheet: Sheet
    # By quad: whether it is one of the band, and its place on the profile, -1 where it has none.
    inside: numpy.ndarray
    places: numpy.ndarray
    openings: list[Opening]


def cleared(sheet: Sheet, band: Profile, quad: float, shortest: float) -> Region | None:
    # The longest part of the band that nothing winds round. shortest: in quads.
    for _ in range(_CUTS):
        region = _region(sheet, band, quad)
        if region is None:
            return None
        in_the_way = [each for each in region.openings if not each.whole and not each.is_joint()]
        if not in_the_way:
            return region if all(each.row for each in region.openings) else None
        free = numpy.ones(len(band), dtype=bool)
        for each in in_the_way:
            free[max(0, each.places[0] - _SPARE) : each.places[1] + _SPARE + 1] = False
        start, end = max(stretches(free), key=lambda run: (run[1] - run[0], run), default=(0, 0))
        if (end - start) * band.step < shortest * quad:
            return None
        band = band.part(start, end)
    return None


def _region(sheet: Sheet, band: Profile, quad: float) -> Region | None:
    placed = band.placed(sheet.middles, sheet.ways, _ON * quad)
    inside = placed.places >= 0
    if not inside.any():
        return None
    patches = sheet.patches(inside)
    inside &= patches == numpy.bincount(patches[inside]).argmax()
    inside |= _dents(sheet, band, inside, _IN_DENT * quad)
    away = _rings_away(sheet, inside)
    openings = [
        _opening(sheet, band, inside, away, _Ring(beside, placed))
        for beside in _rings_of_quads(sheet, away == 1)
    ]
    return Region(band, sheet, inside, placed.places, openings)


def _dents(sheet: Sheet, band: Profile, inside: numpy.ndarray, reach: float) -> numpy.ndarray:
    # The quads of small patches that all lie close to the band, whichever way they face.
    patches = sheet.patches(~inside)
    sizes = numpy.bincount(patches[~inside], minlength=len(inside))
    small = ~inside & (sizes[patches] < _DENT)
    placed = band.placed(sheet.middles[small], sheet.ways[small], reach, -1.0)
    far = patches[small][placed.distances >= reach]
    return small & ~numpy.isin(patches, far)


def _rings_away(sheet: Sheet, inside: numpy.ndarray) -> numpy.ndarray:
    # How many quads each one is away from the band; none that is farther than counts is told.
    away = numpy.where(inside, 0, _BEYOND + 1)
    front = numpy.flatnonzero(inside)
    for ring in range(1, _BEYOND + 1):
        front = numpy.unique(sheet.around(front, away > _BEYOND))
        away[front] = ring
    return away


def _rings_of_quads(sheet: Sheet, chosen: numpy.ndarray) -> Iterator[numpy.ndarray]:
    # The chosen quads in groups that hang together over their vertices.
    numbers = numpy.flatnonzero(chosen)
    corners = sheet.mesh.quads[numbers].ravel()
    order = numpy.argsort(corners, kind="stable")
    same = corners[order][1:] == corners[order][:-1]
    first, second = order[:-1][same] // 4, order[1:][same] // 4
    labels = connected_labels(len(numbers), first, second)
    for label in numpy.unique(labels):
        yield numbers[labels == label]


class _Ring:
    # The quads round one opening.
    def __init__(self, quads: numpy.ndarray, placed: Placed) -> None:
        self.quads = quads
        self.places = placed.places
        self._turns = placed.turns[quads]

    def is_whole(self) -> bool:
        parts = (self._turns * _PARTS / 2 / numpy.pi).astype(int)
        return len(numpy.unique(parts)) >= _ALL_ROUND

    def span(self) -> float:
        turns = numpy.sort(numpy.append(self._turns, self._turns.min() + 2 * numpy.pi))
        return float(numpy.degrees(2 * numpy.pi - numpy.diff(turns).max()))


def _opening(
    sheet: Sheet, band: Profile, inside: numpy.ndarray, away: numpy.ndarray, ring: _Ring
) -> Opening:
    near = numpy.zeros(len(inside), dtype=bool)
    near[ring.quads] = True
    front = ring.quads
    for beyond in range(2, _BEYOND + 1):
        front = sheet.around(front, (away == beyond) & ~near)
        near[front] = True
    touched = ring.places[sheet.around(ring.quads, inside)]
    touched = touched[touched >= 0]
    whole, centre = ring.is_whole(), None
    if whole:
        middle = band.middles[int(numpy.median(touched))] if len(touched) else numpy.zeros(2)
        axis = band.axis
        centre = Centre(axis.place + middle[0] * axis.first + middle[1] * axis.second, axis.way)
        near = _round_axis(sheet, inside, near, ring.quads, centre)
    row = closed_row(sheet, inside, numpy.flatnonzero(near), centre)
    places = (int(touched.min()), int(touched.max())) if len(touched) else (0, 0)
    return Opening(whole, ring.span(), places, ring.quads, row)


def _round_axis(
    sheet: Sheet,
    inside: numpy.ndarray,
    near: numpy.ndarray,
    ring: numpy.ndarray,
    centre: Centre,
) -> numpy.ndarray:
    # The row may lie on the band as well; what crosses the axis is no part of the ring.
    near, front = near.copy(), ring
    for _ in range(_BEFORE):
        front = sheet.around(front, inside & ~near)
        near[front] = True
    out = sheet.middles - centre.place
    away = numpy.linalg.norm(out - (out @ centre.way)[:, None] * centre.way, axis=1)
    return near & (away > _INMOST * numpy.median(away[ring]))
