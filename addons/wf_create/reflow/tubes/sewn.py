# New quads of a band sewn into the mesh in the place of the old ones: rows from the foot of each
# joint up to what stands there, and the surface round it evened.
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy

from ...services.surface_fit import folded_vertices
from ...services.surface_topology import grown, quad_vertex_normals
from ..crossing import crossing_quads
from ..quad_mesh import QuadMesh
from ..vectors import soft_unit
from .band_ends import Stretch
from .band_grid import BandGrid
from .band_skin import BandSkin
from .patched import Patched, facing_like, patched

# How often the vertices round the joints are evened: at first all of them, then every other time
# only those that are still folded or crossing are looked for.
_ROUNDS, _ALL = 60, 12
# Degrees: a quad with a corner beyond these is a fault. One that folds and a pair that crosses
# count as many.
_SHARP, _FLAT, _BROKEN = 28, 152, 3


@dataclass(frozen=True)
class NewBand:
    grid: BandGrid
    # Of the vertices of the grid.
    points: numpy.ndarray
    # For each joint the vertices of the grid round its opening, and those of the mesh round what
    # stands there.
    outlines: Sequence[numpy.ndarray]
    rows: Sequence[Sequence[int]]


@dataclass(frozen=True)
class SewnBand:
    mesh: QuadMesh
    # What is wrong with the new quads, and whether any fold or cross.
    faults: int
    is_broken: bool


def sewn(stretch: Stretch, skin: BandSkin, new: NewBand) -> SewnBand | None:
    # None where the band does not close.
    mesh = stretch.region.sheet.mesh
    cloth = _Cloth(mesh.points, new)
    for outline, row in zip(new.outlines, new.rows, strict=True):
        cloth.add_collar(outline, numpy.array(row), skin, stretch.quad)
    quads = cloth.quads()
    after = patched(stretch.region.sheet, stretch.quads, cloth.points, quads)
    if after is None:
        return None
    since = len(after.mesh.quads) - len(quads)
    is_free = numpy.isin(after.before, numpy.concatenate(cloth.free))
    evened = _evened(after, is_free, since, skin)
    return SewnBand(evened, *_faults(evened, since))


class _Cloth:
    # The points of the mesh, then the new ones. free: the numbers of those that are evened.
    def __init__(self, points: numpy.ndarray, new: NewBand) -> None:
        grid = new.grid
        coming = len(points) + numpy.cumsum(~grid.is_old) - 1
        self._numbers = numpy.where(grid.is_old, grid.vertices, coming)
        self.points = numpy.concatenate((points, new.points[~grid.is_old]))
        self.free = [self._numbers[grid.round_joint]]
        self._quads, self._collars = self._numbers[grid.quads], []

    def add_collar(
        self, outline: numpy.ndarray, row: numpy.ndarray, skin: BandSkin, quad: float
    ) -> None:
        # The rows from the foot of a joint to the closed row round what stands there.
        outline = self._numbers[outline]
        row = self._turned_to(outline, row)
        start, end = self.points[outline], self.points[row]
        gap = numpy.median(numpy.linalg.norm(start - end, axis=1))
        count, rows = max(1, round(gap / quad)), [outline]
        for step in range(1, count):
            between = skin.nearest(start * (1 - step / count) + end * (step / count))
            rows.append(numpy.arange(len(self.points), len(self.points) + len(outline)))
            self.points = numpy.concatenate((self.points, between))
            self.free.append(rows[-1])
        for low, high in pairwise([*rows, row]):
            corners = low, high, numpy.roll(high, -1), numpy.roll(low, -1)
            self._collars.append(numpy.stack(corners, axis=1))

    def _turned_to(self, outline: numpy.ndarray, row: numpy.ndarray) -> numpy.ndarray:
        # The row from the vertex on, and that way round, that lies nearest to the outline.
        ways = [numpy.roll(way, -by) for by in range(len(row)) for way in (row, row[::-1])]
        places = self.points[outline]
        return min(
            ways,
            key=lambda way: (numpy.linalg.norm(places - self.points[way], axis=1) ** 2).sum(),
        )

    def quads(self) -> numpy.ndarray:
        if not self._collars:
            return self._quads
        collars = facing_like(numpy.concatenate(self._collars), self._quads)
        return numpy.concatenate((self._quads, collars))


def _evened(after: Patched, is_free: numpy.ndarray, since: int, skin: BandSkin) -> QuadMesh:
    # Each free vertex goes towards the middle of those beside it and back onto the surface.
    mesh, grid = after.mesh, after.grid
    if not is_free.any():
        return mesh
    points, quads = mesh.points.copy(), mesh.quads
    start, end = grid.pairs.T.ravel(), grid.pairs[:, ::-1].T.ravel()
    for step in range(_ROUNDS):
        if step >= _ALL and step % 2 == 0:
            is_free = _is_wrong(QuadMesh(points, quads), since)
            if not is_free.any():
                break
            is_free = grown(is_free, grid.pairs)
        ways = quad_vertex_normals(points, quads)[is_free]
        beside = [numpy.bincount(start, points[end, axis], len(points)) for axis in range(3)]
        beside = numpy.stack(beside, axis=1)[is_free]
        middles = 0.5 * points[is_free] + 0.5 * beside / grid.valence[is_free][:, None]
        points[is_free] = skin.nearest_facing(middles, ways)
    return QuadMesh(points, quads)


def _is_wrong(mesh: QuadMesh, since: int) -> numpy.ndarray:
    # The vertices of quads that fold, and of those that cross one from number `since` on.
    wrong = numpy.array(folded_vertices(mesh.points, mesh.quads), dtype=bool)
    crossing = list(crossing_quads(mesh, since))
    if crossing:
        wrong[mesh.quads[numpy.array(crossing)]] = True
    return wrong


def _faults(mesh: QuadMesh, since: int) -> tuple[int, bool]:
    folded = folded_vertices(mesh.points, mesh.quads)[mesh.quads[since:]].any(axis=1)
    broken = _BROKEN * (int(folded.sum()) + len(crossing_quads(mesh, since)))
    corners = mesh.points[mesh.quads[since:]]
    ahead = soft_unit(numpy.roll(corners, -1, axis=1) - corners)
    behind = soft_unit(numpy.roll(corners, 1, axis=1) - corners)
    angles = numpy.degrees(numpy.arccos(numpy.clip((ahead * behind).sum(axis=2), -1, 1)))
    sharp = ((angles < _SHARP) | (angles > _FLAT)).any(axis=1)
    return broken + int(sharp.sum()), broken > 0
