# What of a band is laid again: from one closed row to the other, or to the middle of a cap.
from dataclasses import dataclass
from functools import cached_property
from typing import Self

import numpy

from .openings import Opening, Region
from .profiles import Placed
from .row_heights import half_turn

# In quads, how far a row may lie from the profile.
_NEAR = 2.5
# The least cosine between the way a row looks and the one the profile looks; below minus one
# only the distance counts.
_FACING, _ANY_WAY = 0.2, -1.1
# How many of the quads of the band lie between its end rows, as a share: fewer or more than that,
# and the rows do not close it off.
_CLOSED_OFF = (0.2, 1.6)


@dataclass(frozen=True)
class Direction:
    # Places of the profile counted from one of its ends.
    last: int
    back: bool

    def counted[Places: (float, numpy.ndarray)](self, places: Places) -> Places:
        # The way there and the way back again.
        return self.last - places if self.back else places


@dataclass(frozen=True)
class EndRow:
    # A closed row at an end of a band, round the axis the way the angle grows.
    vertices: list[int]
    turns: numpy.ndarray
    places: numpy.ndarray

    @cached_property
    def place(self) -> float:
        return float(numpy.median(self.places))

    def rolled(self, by: int) -> Self:
        return type(self)(
            self.vertices[by:] + self.vertices[:by],
            numpy.roll(self.turns, -by),
            numpy.roll(self.places, -by),
        )


@dataclass(frozen=True)
class Stretch:
    region: Region
    quad: float
    direction: Direction
    start: EndRow
    # None where the band ends in a cap.
    stop: EndRow | None
    # The quads that go, and what stands on them.
    quads: numpy.ndarray
    joints: list[Opening]

    @property
    def end(self) -> float:
        return self.stop.place if self.stop else float(self.direction.last)

    @cached_property
    def radii(self) -> numpy.ndarray:
        # By place, counted from the start.
        radii = self.region.band.points[:, 0]
        return radii[::-1] if self.direction.back else radii

    def on_profile(self, vertices: list[int]) -> tuple[numpy.ndarray, numpy.ndarray]:
        # The angle of each vertex and its place counted from the start; nan for one off the band.
        placed = row_on_band(self.region, vertices, self.quad)
        places = self.direction.counted(placed.places.astype(float))
        return placed.turns, numpy.where(placed.places >= 0, places, numpy.nan)


def row_on_band(region: Region, row: list[int], quad: float, facing: float = _FACING) -> Placed:
    sheet, band = region.sheet, region.band
    points, ways = sheet.mesh.points[row], sheet.corner_ways[row]
    placed = band.placed(points, ways, _NEAR * quad, facing)
    if (placed.places < 0).all():
        # A row in a narrow gap can look the other way.
        return band.placed(points, ways, _NEAR * quad, _ANY_WAY)
    return placed


def stretch_of(region: Region, quad: float) -> Stretch | None:
    band = region.band
    whole = [each.row for each in region.openings if each.whole]
    ends = sorted(((_place_of(region, row, quad), row) for row in whole), key=lambda end: end[0])
    # One row for each end that is no cap, and one at least.
    if not ends or len(ends) != 2 - sum(band.capped):
        return None
    if any(numpy.isnan(place) for place, _ in ends):
        return None
    first = 0 if band.capped[0] else ends[0][0]
    last = len(band) - 1 if band.capped[1] else ends[-1][0]
    quads = _between(region, (first + last) / 2)
    share = len(quads) / region.inside.sum()
    if not _CLOSED_OFF[0] <= share <= _CLOSED_OFF[1]:
        return None
    within = set(region.sheet.mesh.quads[quads].ravel().tolist())
    joints = [each for each in region.openings if not each.whole and within.issuperset(each.row)]
    direction = Direction(len(band) - 1, band.capped[0])
    rows = [_end_row(region, row, quad, direction) for _, row in ends]
    if direction.back:
        rows = rows[::-1]
    start, stop = rows if len(rows) == 2 else (rows[0], None)
    return Stretch(region, quad, direction, start, stop, quads, joints)


def _place_of(region: Region, row: list[int], quad: float) -> float:
    places = row_on_band(region, row, quad).places
    return float(numpy.median(places[places >= 0])) if (places >= 0).any() else numpy.nan


def _between(region: Region, middle: float) -> numpy.ndarray:
    # The quads that the rows shut in with the one nearest to the middle of the band.
    inside = numpy.flatnonzero(region.inside)
    start = inside[numpy.argmin(numpy.abs(region.places[inside] - middle))]
    patches = region.sheet.parted([each.row for each in region.openings])
    return numpy.flatnonzero(patches == patches[start])


def _end_row(region: Region, row: list[int], quad: float, direction: Direction) -> EndRow:
    turns = row_on_band(region, row, quad).turns
    if half_turn(numpy.diff(numpy.append(turns, turns[0]))).sum() <= 0:
        row = row[::-1]
    placed = row_on_band(region, row, quad)
    places = direction.counted(placed.places.astype(float))
    known = placed.places >= 0
    return EndRow(row, placed.turns, numpy.where(known, places, numpy.median(places[known])))
