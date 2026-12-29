# Rule for every step that lays rows: none may cut a part of the shape away, or crush a loose piece.
from collections.abc import Iterator

import numpy
from mathutils.bvhtree import BVHTree

from ...services.surface_topology import connected_labels
from ..native import NearestPlaces
from ..quad_mesh import QuadMesh
from .made_mesh import without_loose

# In quads: farther than this from the mesh a place of the shape is lost. Every third is looked at.
_REACH, _EVERY = 2.5, 3
# How much more of the shape a step may lose.
_MORE = 3e-4
# How much of its surface a loose piece keeps, and the parts of its way that are tried for that.
_LEAST_LEFT = 0.85
_PARTS_OF_WAY = (0.7, 0.4, 0.2, 0.0)


class KeptSurface:
    def __init__(self, points: numpy.ndarray) -> None:
        self._places = points[::_EVERY]
        self._known: tuple[QuadMesh, float] | None = None

    def kept(self, before: QuadMesh, after: QuadMesh) -> QuadMesh | None:
        # What may stay of a step: all of it, or all but the pieces that it spoiled. None when that
        # does not help.
        if after is before:
            return after
        after = _uncrushed(before, after)
        if not self.loses(before, after):
            return after
        mended = self._handed_back(before, after)
        return None if mended is None or self.loses(before, mended) else mended

    def loses(self, before: QuadMesh, after: QuadMesh) -> bool:
        return self._lost(after) > self._lost(before) + _MORE

    def _lost(self, mesh: QuadMesh) -> float:
        # The mesh that came out of one step goes into the next.
        if self._known is None or self._known[0] is not mesh:
            triangles = numpy.concatenate((mesh.quads[:, [0, 1, 2]], mesh.quads[:, [0, 2, 3]]))
            away = NearestPlaces(mesh.points, triangles)(self._places)[3]
            self._known = mesh, float((away > _REACH * _typical_side(mesh)).mean())
        return self._known[1]

    def _handed_back(self, before: QuadMesh, after: QuadMesh) -> QuadMesh | None:
        # Only the pieces that something was cut away from go back to what they were.
        old, new = _pieces(before), _pieces(after)
        count = int(old.max()) + 1
        if count == 1 or int(new.max()) + 1 != count:
            return None
        old_tree = BVHTree.FromPolygons(before.points.tolist(), before.quads.tolist())
        middles = after.points[after.quads].mean(axis=1)
        near = old[[old_tree.find_nearest(place)[2] for place in middles.tolist()]]
        was = [int(numpy.bincount(near[new == i], minlength=count).argmax()) for i in range(count)]
        if len(set(was)) < count:
            return None
        spoiled = set(self._cut_away(before, after, old_tree, old))
        if not spoiled or len(spoiled) == count:
            return None
        gone = numpy.isin(numpy.array(was)[new], list(spoiled))
        back = before.quads[numpy.isin(old, list(spoiled))] + len(after.points)
        points = numpy.concatenate((after.points, before.points))
        return without_loose(QuadMesh(points, numpy.concatenate((after.quads[~gone], back))))

    def _cut_away(
        self, before: QuadMesh, after: QuadMesh, old_tree: BVHTree, pieces: numpy.ndarray
    ) -> Iterator[int]:
        reach = _REACH * _typical_side(before)
        tree = BVHTree.FromPolygons(after.points.tolist(), after.quads.tolist())
        for place in self._places.tolist():
            if tree.find_nearest(place, reach)[0] is None:
                quad = old_tree.find_nearest(place, reach)[2]
                if quad is not None:
                    yield int(pieces[quad])


def _uncrushed(before: QuadMesh, after: QuadMesh) -> QuadMesh:
    # A thin piece can fold up and still lie near all of the shape. One that a step only moved, and
    # that lost much of its surface by it, moves as far as it can without that.
    if not numpy.array_equal(before.quads, after.quads):
        return after
    pieces = _pieces(before)
    count = int(pieces.max()) + 1
    if count == 1:
        return after
    piece_of = numpy.zeros(len(before.points), dtype=numpy.int64)
    piece_of[before.quads] = pieces[:, None]
    least = _LEAST_LEFT * numpy.bincount(pieces, _areas(before))
    way, parts, moved = after.points - before.points, numpy.ones(count), after
    for part in _PARTS_OF_WAY:
        crushed = numpy.bincount(pieces, _areas(moved)) < least
        if not crushed.any():
            break
        parts[crushed] = part
        moved = QuadMesh(before.points + parts[piece_of][:, None] * way, before.quads)
    return moved


def _pieces(mesh: QuadMesh) -> numpy.ndarray:
    # The number of the loose piece that each quad belongs to.
    first, others = numpy.repeat(mesh.quads[:, 0], 3), mesh.quads[:, 1:].ravel()
    labels = connected_labels(len(mesh.points), first, others)
    return numpy.unique(labels[mesh.quads[:, 0]], return_inverse=True)[1].ravel()


def _areas(mesh: QuadMesh) -> numpy.ndarray:
    a, b, c, d = mesh.points[mesh.quads].transpose(1, 0, 2)
    return numpy.linalg.norm(numpy.cross(c - a, d - b), axis=1) / 2


def _typical_side(mesh: QuadMesh) -> float:
    return float(numpy.sqrt(_areas(mesh).sum() / len(mesh.quads)))
