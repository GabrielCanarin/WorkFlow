# A band laid again: level closed rows at the lines of the shape, straight columns, an opening for
# everything that stands on it and a block of quads in the middle of a cap.
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import cached_property

import numpy

from ..quad_mesh import QuadMesh
from .band_ends import Stretch, stretch_of
from .band_grid import BandGrid, grid_of, spanned
from .band_skin import BandSkin
from .joints import joint_of, with_columns
from .openings import Region
from .profiles import Part
from .row_heights import Extent, RoundLine, Rows, lines_round, rows_between
from .sewn import NewBand, SewnBand, sewn
from .weave import woven

# In quads, how far a new vertex goes to find the surface, and one in the middle of a cap.
_REACH, _CAP_REACH = 1.2, 6.0
# A few sharp corners at the foot of each joint are no reason to lay the band once more.
_FOOT_CORNERS = 3


@dataclass(frozen=True)
class LaidBand:
    mesh: QuadMesh
    # The places of the closed rows that stay round what stands on the band.
    joints: list[numpy.ndarray]
    # What is wrong with the new quads: folds and crossings weigh most.
    faults: int
    is_broken: bool


class BandLayer:
    def __init__(self, region: Region, part: Part) -> None:
        self.region, self._part = region, part
        self._skin = BandSkin(part, region.band)
        self._known: dict[tuple[float, float], LaidBand | None] = {}

    @property
    def has_joints(self) -> bool:
        return any(not opening.whole for opening in self.region.openings)

    @cached_property
    def _stretch(self) -> Stretch | None:
        return stretch_of(self.region, self._part.quad)

    def laid(self, high: float, margin: float) -> LaidBand | None:
        # high: of a row, in quads. margin: how many quads round the foot of a joint the grid ends.
        # None where the rows and the columns do not work out.
        if (high, margin) not in self._known:
            self._known[high, margin] = self._newly_laid(high, margin)
        return self._known[high, margin]

    def _newly_laid(self, high: float, margin: float) -> LaidBand | None:
        stretch = self._stretch
        if stretch is None:
            return None
        rows = self._rows(stretch, high)
        joints = [joint_of(stretch, opening, rows, margin) for opening in stretch.joints]
        if any(joint is None for joint in joints):
            return None
        joints = with_columns(stretch, joints)
        weave = None if joints is None else woven(stretch, rows, joints)
        if weave is None:
            return None
        grid = grid_of(stretch, weave, rows, joints)
        points = self._points(stretch, grid, weave.rim)
        outlines = [grid.numbers_of(outline) for outline in weave.outlines]
        new = NewBand(grid, points, outlines, [joint.row for joint in joints])
        band = sewn(stretch, self._skin, new)
        return band and self._judged(band, new)

    def _rows(self, stretch: Stretch, high: float) -> Rows:
        step, quad, counted = self.region.band.step, stretch.quad, stretch.direction.counted
        lines = [
            replace(line, place=counted(line.place), places=counted(line.places))
            for line in self._lines
        ]
        lines.sort(key=lambda line: line.place)
        radii = None if stretch.stop else stretch.radii / quad
        extent = Extent(stretch.start.place, stretch.end, radii)
        return rows_between(extent, lines, high * quad / step, quad / step)

    @cached_property
    def _lines(self) -> list[RoundLine]:
        return lines_round(self.region.band, self._part.guides, self._part.quad)

    def _points(self, stretch: Stretch, grid: BandGrid, rim: Sequence[int]) -> numpy.ndarray:
        skin, counted = self._skin, stretch.direction.counted
        points, ways = skin.seen(grid.turns, counted(grid.places))
        old, block = grid.is_old, grid.in_block
        points[old] = self.region.sheet.mesh.points[grid.vertices[old]]
        onto = ~old & ~block
        points[onto] = skin.met(points[onto], ways[onto], _REACH)
        if not block.any():
            return points
        points[block] = points[grid.numbers_of(rim)].mean(axis=0)
        points = spanned(points, grid.pairs[block[grid.pairs].any(axis=1)], block)
        axis = self.region.band.axis.way
        _, facing = skin.seen(numpy.zeros(1), numpy.array([counted(stretch.end)]))
        ways = numpy.repeat(axis[None] * numpy.sign(facing[0] @ axis), block.sum(), axis=0)
        points[block] = skin.met(points[block], ways, _CAP_REACH)
        return points

    def _judged(self, band: SewnBand, new: NewBand) -> LaidBand:
        before, faults = self.region.sheet.mesh.points, band.faults
        if not band.is_broken:
            standing = sum(not opening.whole for opening in self.region.openings)
            faults = max(0, faults - _FOOT_CORNERS * standing)
        rows = [before[row] for row in new.rows]
        return LaidBand(band.mesh, rows, faults, band.is_broken)
