# The parts of a shape that turn round an axis, laid again as level closed rows. What does not turn,
# and a band that does not work out, stays as it is.
from collections.abc import Iterable
from itertools import pairwise

import numpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from ...services.polylines import point_tree
from ..quad_mesh import QuadMesh
from .band_ends import row_on_band
from .band_layer import BandLayer, LaidBand
from .bands import bands
from .openings import Region, cleared
from .profiles import Part, Profile, turned_bodies
from .sheet import Sheet

# In quads, how much a band is cut short at its start and its end, one after the other, until its
# end rows fit; and what each quad cut off weighs against a fault.
_CUTS = (
    *((0, 0), (0, 2), (2, 0), (0, 4), (4, 0), (2, 2), (0, 7), (4, 4)),
    *((7, 0), (0, 11), (7, 7), (11, 4), (4, 11), (15, 0), (0, 15)),
)
_CUT_WEIGHT = 0.5
# How many different ends are tried once one of them works out.
_MOST_ENDS = 4
# The faults of a band that is good enough to stop at, and of the worst that is laid at all.
_FEW_FAULTS, _MOST_FAULTS = 12, 40
# How high the rows are, as a share, and in quads how far from the foot of a joint the grid ends:
# to choose the ends of a band with, and to lay it.
_END_HEIGHTS, _MARGIN = (1.0, 0.93, 1.07), 0.35
_WAYS = ((1.0, 0.35), (0.93, 0.35), (1.08, 0.35), (1.2, 0.35))
_WAYS_WITH_JOINTS = (
    *((1.0, 0.35), (0.95, 0.35), (1.05, 0.35)),
    *((1.0, 0.7), (1.0, 0.0), (1.12, 0.5), (0.9, 0.5)),
)
# Faults of a laid band that end the search at once, and after how many ways one ends it that
# nothing folds or crosses in.
_NO_FAULTS, _ENOUGH_WAYS = 6, 3
# The edges of an end row that goes straight round, by the length of the circle in quads.
_ROUND = (0.72, 1.45)
_ROW_FACING = 0.7
# In quads, the shortest band, and the shortest one of a piece that stands on a joint.
_SHORTEST, _SHORTEST_ON_JOINT = 12, 6
# Such a piece has so many quads, a share of the mesh at most, and so many triangles of the shape.
_PIECE_QUADS, _PIECE_SHARE, _PIECE_TRIANGLES = 40, 0.1, 200
# In quads, how far the row round a joint may be from where it was when the joint was found.
_SAME_ROW = 0.3


def laid_bodies(part: Part, mesh: QuadMesh, high: float) -> QuadMesh:
    # high: of a row, in quads.
    layers = _Layers(part, high)
    mesh, joints = layers.laid(mesh, turned_bodies(part), _SHORTEST)
    for row in joints:
        piece = _piece_on(row, part, mesh)
        if piece is not None:
            mesh, _ = layers.laid(mesh, turned_bodies(piece, most=1), _SHORTEST_ON_JOINT)
    return mesh


class _Layers:
    def __init__(self, part: Part, high: float) -> None:
        self._part, self._high = part, high

    def laid(
        self, mesh: QuadMesh, bodies: Iterable[Profile], shortest: float
    ) -> tuple[QuadMesh, list[numpy.ndarray]]:
        # Also the places of the rows round what stands on the bands.
        joints = []
        for band in bands(bodies, self._part.quad, shortest):
            layer = self._with_best_ends(Sheet(mesh), band, shortest)
            if layer is None:
                continue
            laid = self._best_laid(layer)
            if laid is not None:
                mesh = laid.mesh
                joints += laid.joints
        return mesh, joints

    def _with_best_ends(self, sheet: Sheet, band: Profile, shortest: float) -> BandLayer | None:
        # The band, or as much of it as has end rows it can be laid between.
        best, least, seen, count = None, numpy.inf, set(), 0
        for region, cut in _with_other_ends(sheet, band, self._part.quad, shortest):
            rows = frozenset(frozenset(opening.row) for opening in region.openings)
            if rows in seen:
                continue
            seen.add(rows)
            if not _goes_round(region, self._part.quad):
                continue
            count += 1
            layer = BandLayer(region, self._part)
            for height in _END_HEIGHTS:
                laid = layer.laid(self._high * height, _MARGIN)
                if laid is None:
                    break
                if laid.faults + cut * _CUT_WEIGHT < least:
                    best, least = layer, laid.faults + cut * _CUT_WEIGHT
                if laid.faults <= _FEW_FAULTS:
                    break
            if least <= _FEW_FAULTS + cut * _CUT_WEIGHT or (best and count >= _MOST_ENDS):
                break
        return best if least <= _MOST_FAULTS else None

    def _best_laid(self, layer: BandLayer) -> LaidBand | None:
        best, count = None, 0
        for height, margin in _WAYS_WITH_JOINTS if layer.has_joints else _WAYS:
            laid = layer.laid(self._high * height, margin)
            if laid is None:
                continue
            if best is None or laid.faults < best.faults:
                best = laid
            count += 1
            if best.faults <= _NO_FAULTS or (count >= _ENOUGH_WAYS and not best.is_broken):
                break
        return best


def _with_other_ends(
    sheet: Sheet, band: Profile, quad: float, shortest: float
) -> Iterable[tuple[Region, int]]:
    # Also how many quads were cut off. A cap stays whole.
    places = quad / band.step
    for before, after in _CUTS:
        if (before and band.capped[0]) or (after and band.capped[1]):
            continue
        start, end = int(before * places), len(band) - int(after * places)
        if end - start < shortest * places:
            continue
        region = cleared(sheet, band.part(start, end), quad, shortest)
        if region is not None:
            yield region, before + after


def _goes_round(region: Region, quad: float) -> bool:
    # Whether no end row cuts a corner or winds.
    for opening in region.openings:
        if not opening.whole:
            continue
        places = row_on_band(region, opening.row, quad, _ROW_FACING).places
        places = places[places >= 0]
        if not len(places):
            return False
        circle = 2 * numpy.pi * numpy.median(region.band.points[places, 0])
        if not _ROUND[0] < len(opening.row) * quad / circle < _ROUND[1]:
            return False
    return True


def _piece_on(row: numpy.ndarray, part: Part, mesh: QuadMesh) -> Part | None:
    # What stands on a joint and closes by itself, to be looked at alone: it has an axis of its own.
    nearest, away = point_tree(mesh.points).nearest(row)
    if away.max() > _SAME_ROW * part.quad:
        return None
    vertices = nearest.tolist()
    vertices = [one for one, after in pairwise([*vertices, vertices[0]]) if one != after]
    sheet = Sheet(mesh)
    edges = sheet.edges_along([vertices])
    if len(edges) < len(vertices):
        return None
    patches = sheet.parted([vertices])
    beside = numpy.flatnonzero(sheet.grid.edge.ravel() == edges[0]) // 4
    quads = min((patches == patches[quad] for quad in beside), key=numpy.count_nonzero)
    if not _PIECE_QUADS <= quads.sum() <= _PIECE_SHARE * len(quads):
        return None
    corners = mesh.points[mesh.quads[quads]].reshape(-1, 3)
    middles = part.facets.middles
    lowest, highest = corners.min(axis=0) - part.quad, corners.max(axis=0) + part.quad
    close = numpy.flatnonzero(((middles > lowest) & (middles < highest)).all(axis=1))
    skin = BVHTree.FromPolygons(mesh.points.tolist(), mesh.quads.tolist())
    on_piece = [quads[skin.find_nearest(Vector(place))[2]] for place in middles[close]]
    triangles = close[numpy.array(on_piece, dtype=bool)]
    return part.piece(triangles) if len(triangles) >= _PIECE_TRIANGLES else None
