# The limbs of a shape laid again as tubes, where that takes irregular vertices away: closed level
# rows round them and columns that run straight along. Both sides of a shape get the same.
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from ...services.polylines import point_tree
from ...services.surface_topology import grown, quad_vertex_normals
from ..crossing import crossing_quads
from ..native import folded_points
from ..quad_mesh import QuadMesh, edge_uses, edges_of
from ..shape import Shape
from .choice import Ends, Work, best_ends
from .crossings import sharp_lines_across
from .ease import eased
from .faces import Faces
from .find import Limb, limbs_of, with_twins
from .lay import LaidLimb, Laying
from .skin import Skin
from .sleeve import Sleeve, sleeve_of
from .terrain import Terrain

_MOST_LIMBS = 8
# A limb is laid again so many times at most. It is known by its middle in cells of so many quads,
# and one that lies less than this many cells away is the same.
_MOST_TIMES, _CELL, _SAME_CELL = 2, 3, 2.1
# How even a shape is that counts as alike on both sides though its quads are not.
_EVEN = 0.8
# In quads: how far the vertex across may lie from its place, and how many of them must be there.
_ACROSS, _LEAST_ACROSS = 0.1, 0.93
# A limb with more of its vertices across from each other than this share is its own image.
_OWN_IMAGE = 0.5
# How many columns are tried, as shares of the girth in quads, and what each side has to gain.
_FEWEST, _MOST, _LEAST_COLUMNS, _LEAST_GAIN = 0.72, 1.35, 6, 1.5
# How much more than round a tube of that girth the surface has to turn across a line that counts.
_BEND = 1.2
# In quads: how close to a line of the shape a vertex stays where it is, how many rows round the
# new ones move with them, and how far the old mesh may lie from the new one.
_ON_LINE, _AROUND, _LOST = 0.3, 3, 0.75
_EASE_ROUNDS = 2
_REGULAR = 4


def ringed_limbs(shape: Shape, mesh: QuadMesh) -> QuadMesh:
    # Every pass starts from the mesh of the last one, until no limb gains any more.
    work = _Limbs(shape)
    laid = mesh
    for _ in range(_MOST_LIMBS):
        after = work.with_one_more(laid)
        if after is None:
            break
        laid = after
    if laid is mesh:
        return mesh
    for _ in range(_EASE_ROUNDS):
        laid = eased(shape, mesh, laid)
    return laid


class _Before:
    # A mesh with what every try on it needs.
    def __init__(self, mesh: QuadMesh) -> None:
        self.mesh, self.faces = mesh, Faces(mesh.quads)
        self.normals = quad_vertex_normals(mesh.points, mesh.quads)
        valence = numpy.bincount(edges_of(mesh.quads).ravel(), minlength=len(mesh.points))
        self.irregular = valence != _REGULAR

    @cached_property
    def places(self) -> KDTree:
        return point_tree(self.mesh.points)

    @cached_property
    def crossings(self) -> int:
        return len(crossing_quads(self.mesh))


@dataclass(frozen=True)
class _Joined:
    mesh: QuadMesh
    # Which vertices are new, and which belong to a row on a line of the shape.
    new: numpy.ndarray
    corner: numpy.ndarray


class _Limbs:
    def __init__(self, shape: Shape) -> None:
        self._shape, self._skin = shape, Skin(shape)
        self._alike = shape.mirror is not None or self._skin.evenness() > _EVEN
        lines = [line.points for line in shape.guides]
        self._lines = point_tree(numpy.concatenate(lines)) if lines else None
        # What did not hold or was laid often enough is not tried again.
        self._closed: list[numpy.ndarray] = []
        self._times: dict[tuple[float, ...], int] = {}

    def with_one_more(self, mesh: QuadMesh) -> QuadMesh | None:
        # The mesh with the first limb that gains and holds, or None.
        quad, terrain = self._shape.quad, Terrain.of_quads(mesh)
        limbs = limbs_of(terrain, quad)
        if not limbs:
            return None
        groups = with_twins(limbs, terrain, self._shape) if self._alike else [(x,) for x in limbs]
        before = _Before(mesh)
        for group in groups:
            cell = numpy.round(group[0].middle / (_CELL * quad))
            if any(numpy.linalg.norm(cell - other) < _SAME_CELL for other in self._closed):
                continue
            parts = self._laid_again(before, group)
            if not parts:
                continue
            after = self._settled(_joined(mesh, parts))
            if not _holds(before, after, parts, quad):
                self._closed.append(cell)
                continue
            key = tuple(cell.tolist())
            self._times[key] = self._times.get(key, 0) + 1
            if self._times[key] >= _MOST_TIMES:
                self._closed.append(cell)
            return after
        return None

    def _laid_again(self, before: _Before, group: Sequence[Limb]) -> list[LaidLimb]:
        # The limb and the one across from it as tubes, or nothing where that gains too little.
        quad = self._shape.quad
        sleeves = [sleeve_of(self._shape, before.mesh, before.faces, limb) for limb in group]
        if None in sleeves:
            return []
        across = self._across(before, sleeves[0]) if self._alike else None
        if across is not None:
            if numpy.isin(list(across.values()), sleeves[0].vertices).mean() > _OWN_IMAGE:
                # A limb in the plane between both sides cannot be laid on one and copied.
                return []
            sleeves = sleeves[:1]
        elif self._alike and len(sleeves) == 1:
            # The limb across is there but its quads lie otherwise: nothing would match it.
            return []
        works = [self._work(before, *pair) for pair in zip(sleeves, group, strict=False)]
        round_ = round(group[0].girth / quad)
        counts = range(max(_LEAST_COLUMNS, int(_FEWEST * round_)), int(_MOST * round_) + 1)
        ends = best_ends(works, counts, quad)
        if ends is None or ends.gain < _LEAST_GAIN * len(works):
            return []
        parts = self._parts(before.mesh, ends)
        if across is not None:
            twin = self._copied(before, parts[0], across)
            if twin is None:
                return []
            parts.append(twin)
        return parts

    def _across(self, before: _Before, sleeve: Sleeve) -> dict[int, int] | None:
        # The vertex on the other side for each one of a sleeve, where both sides have the same
        # quads.
        places = self._shape.mirrored(before.mesh.points[sleeve.vertices])
        found = [before.places.find(place)[1:] for place in places.tolist()]
        near = [away < _ACROSS * self._shape.quad for _, away in found]
        if numpy.mean(near) <= _LEAST_ACROSS:
            return None
        pairs = zip(sleeve.vertices.tolist(), found, near, strict=True)
        return {vertex: other for vertex, (other, _), is_near in pairs if is_near}

    def _work(self, before: _Before, sleeve: Sleeve, limb: Limb) -> Work:
        quad, vertices = self._shape.quad, sleeve.vertices
        points = before.mesh.points
        far = float(numpy.ptp(points, axis=0).max())
        seen = self._skin.seen(points[vertices], before.normals[vertices], far)
        bend = _BEND * 360 * quad / limb.girth
        lines = sharp_lines_across(sleeve.chart, self._shape.guides, quad, self._skin, bend)
        return Work(sleeve, seen, before.irregular[vertices], lines)

    def _parts(self, mesh: QuadMesh, ends: Ends) -> list[LaidLimb]:
        layings = [
            Laying(near, far, self._shape.quad)
            for near, far in zip(ends.near, ends.far, strict=True)
        ]
        corners = [laying.corner_rows(self._shape.guides) for laying in layings]
        if len(set(map(len, corners))) > 1:
            # A corner row that only one side shows is left out on both.
            corners = [[] for _ in layings]
        parts, rows = [], None
        for laying, own in zip(layings, corners, strict=True):
            parts.append(laying.laid(mesh, own, rows))
            rows = parts[-1].rows
        return parts

    def _copied(
        self, before: _Before, part: LaidLimb, across: Mapping[int, int]
    ) -> LaidLimb | None:
        # The same limb on the other side, or None where its quads do not match.
        count = len(before.mesh.points)
        to = {vertex: vertex for vertex in part.quads[part.quads >= count].tolist()} | across
        try:
            quads = [[to[vertex] for vertex in row] for row in part.quads.tolist()]
            replaced = [
                before.faces.left[across[second], across[first]]
                for first, second, *_ in before.mesh.quads[part.replaced].tolist()
            ]
        except KeyError:
            return None
        points, quads = self._shape.mirrored(part.points), numpy.array(quads)[:, ::-1]
        return LaidLimb(points, quads, numpy.array(replaced), part.rows, part.corners)

    def _settled(self, joined: _Joined) -> QuadMesh:
        # The new vertices go onto the shape, those of a corner row onto the line, and all of them
        # are evened with the rows round them. Old ones on a line or a border stay.
        quad, new = self._shape.quad, joined.new
        points, quads = joined.mesh.points.copy(), joined.mesh.quads
        lines = [
            self._lines.find(point) if self._lines else (None, -1, numpy.inf)
            for point in points.tolist()
        ]
        on_line = numpy.array([away for *_, away in lines]) < _ON_LINE * quad
        seated = on_line & joined.corner
        for vertex in numpy.flatnonzero(seated).tolist():
            points[vertex] = lines[vertex][0]
        free = ~(on_line & ~new) & ~seated
        facing = quad_vertex_normals(points, quads)
        points[new & free] = self._skin.laid(points[new & free], facing[new & free])
        edges, uses = edge_uses(quads)
        free[edges[uses == 1]] = False
        moving = numpy.flatnonzero(grown(new, edges, _AROUND) & free)
        return self._skin.evened(QuadMesh(points, quads), moving)


def _joined(mesh: QuadMesh, parts: Sequence[LaidLimb]) -> _Joined:
    # The new quads in the place of the old ones, with only the vertices that are used.
    count = len(mesh.points)
    stays = numpy.ones(len(mesh.quads), dtype=bool)
    stays[numpy.concatenate([part.replaced for part in parts])] = False
    first = count + numpy.cumsum([0, *(len(part.points) for part in parts)])
    shifted = [
        numpy.where(part.quads >= count, part.quads + start - count, part.quads)
        for part, start in zip(parts, first, strict=False)
    ]
    corners = [part.corners + start - count for part, start in zip(parts, first, strict=False)]
    points = numpy.concatenate((mesh.points, *(part.points for part in parts)))
    used, quads = numpy.unique(
        numpy.concatenate((mesh.quads[stays], *shifted)), return_inverse=True
    )
    corner = numpy.isin(used, numpy.concatenate(corners))
    return _Joined(QuadMesh(points[used], quads.reshape(-1, 4)), used >= count, corner)


def _holds(before: _Before, after: QuadMesh, parts: Sequence[LaidLimb], quad: float) -> bool:
    # Nothing is open, shared, folded or crossed that was not, and no part of the shape is lost.
    return (
        _lost(before.mesh, after, parts) <= _LOST * quad
        and all(new <= old for new, old in zip(_torn(after), _torn(before.mesh), strict=True))
        and folded_points(after).sum() <= folded_points(before.mesh).sum()
        and len(crossing_quads(after)) <= before.crossings
    )


def _torn(mesh: QuadMesh) -> tuple[int, int]:
    uses = edge_uses(mesh.quads)[1]
    return int((uses == 1).sum()), int((uses > 2).sum())


def _lost(before: QuadMesh, after: QuadMesh, parts: Sequence[LaidLimb]) -> float:
    # The farthest that a place of the quads that went lies from the new ones.
    quads = before.quads[numpy.concatenate([part.replaced for part in parts])]
    places = (before.points[quads].mean(axis=1), before.points[numpy.unique(quads)])
    tree = BVHTree.FromPolygons(after.points.tolist(), after.quads.tolist())
    return max(tree.find_nearest(place)[3] for place in numpy.concatenate(places).tolist())
