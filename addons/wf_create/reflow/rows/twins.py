# The two sides of a mesh as they were laid: which quad is whose twin, and patches that were laid
# in two ways, where the better one is copied over the other.
from dataclasses import dataclass

import numpy

from ...services.surface_grid import Grid
from ..mates import mates
from ..quad_mesh import QuadMesh
from ..shape import Shape
from .judged import judged

# From here on a quad counts as a flaw to the eye, as in `judged`.
_SLANT, _BEND, _TAPER, _JUMP = 35, 25, 1.7, 2
# What an irregular vertex inside a patch counts against the flaws.
_IRREGULAR = 2.0


@dataclass(frozen=True)
class Twins:
    # The mate of each vertex and the twin of each quad, or -1.
    vertices: numpy.ndarray
    quads: numpy.ndarray


def twins_of(mesh: QuadMesh, shape: Shape, quad: float) -> Twins:
    found = mates(mesh, shape, quad)
    if shape.mirror is None:
        return Twins(found, numpy.full(len(mesh.quads), -1))
    numbers = {tuple(sorted(corners)): i for i, corners in enumerate(mesh.quads.tolist())}
    there = found[mesh.quads]
    twins = numpy.full(len(mesh.quads), -1)
    for i in numpy.flatnonzero((there >= 0).all(axis=1)).tolist():
        twins[i] = numbers.get(tuple(sorted(there[i].tolist())), -1)
    return Twins(found, twins)


def with_better_side(mesh: QuadMesh, twins: Twins, shape: Shape) -> QuadMesh:
    # A patch whose outline has a twin but whose inside has not: the better of the two is copied.
    patches = _Patches(mesh, twins)
    points, first = [mesh.points], len(mesh.points)
    dropped, added = numpy.zeros(len(mesh.quads), dtype=bool), []
    for better, worse in patches.pairs():
        within = numpy.setdiff1d(mesh.quads[better], patches.rim(better))
        there = twins.vertices.copy()
        there[within] = first + numpy.arange(len(within))
        first += len(within)
        points.append(shape.mirrored(mesh.points[within]))
        dropped[worse] = True
        added.append(there[mesh.quads[better][:, ::-1]])
    if not added:
        return mesh
    quads, points = numpy.concatenate((mesh.quads[~dropped], *added)), numpy.concatenate(points)
    used, own = numpy.unique(quads, return_inverse=True)
    return QuadMesh(points[used], own.reshape(-1, 4))


class _Patches:
    # The quads without a twin, in patches that hang together over their edges.
    def __init__(self, mesh: QuadMesh, twins: Twins) -> None:
        self._mesh, self._mates = mesh, twins.vertices
        self._grid = Grid.of(mesh.quads, len(mesh.points))
        self._patches = self._apart(numpy.flatnonzero(twins.quads < 0))
        marks = judged(mesh)
        uneven = (marks.taper > _TAPER) | (marks.jump > _JUMP)
        self._flaws = (marks.slant > _SLANT) * 1.0 + (marks.bend > _BEND) + uneven

    def _apart(self, alone: numpy.ndarray) -> list[numpy.ndarray]:
        labels, edges = numpy.arange(len(alone)), self._grid.edge[alone]
        while True:
            least = numpy.full(len(self._grid.pairs), len(alone))
            numpy.minimum.at(least, edges.ravel(), numpy.repeat(labels, 4))
            lower = least[edges].min(axis=1)
            if (lower == labels).all():
                return [alone[labels == label] for label in numpy.unique(labels)]
            labels = lower

    def _rim(self, patch: numpy.ndarray) -> numpy.ndarray:
        uses = numpy.bincount(self._grid.edge[patch].ravel(), minlength=len(self._grid.pairs))
        return self._grid.pairs[uses == 1]

    def rim(self, patch: numpy.ndarray) -> numpy.ndarray:
        return numpy.unique(self._rim(patch))

    def pairs(self) -> list[tuple[numpy.ndarray, numpy.ndarray]]:
        # Two patches whose outlines are twins, the better one first.
        outlines = {_edge_set(self._rim(patch)): patch for patch in self._patches}
        pairs, seen = [], set()
        for outline, patch in outlines.items():
            there = self._mates[numpy.array(list(outline), dtype=numpy.int64).reshape(-1, 2)]
            if outline in seen or not len(there) or (there < 0).any():
                continue
            twin = _edge_set(there)
            seen |= {outline, twin}
            if twin != outline and twin in outlines:
                pairs.append(tuple(sorted((patch, outlines[twin]), key=self._flawed)))
        return pairs

    def _flawed(self, patch: numpy.ndarray) -> float:
        inside = numpy.setdiff1d(self._mesh.quads[patch], self.rim(patch))
        irregular = numpy.abs(self._grid.valence[inside] - 4).sum() / len(patch)
        return self._flaws[patch].mean() + _IRREGULAR * irregular


def _edge_set(edges: numpy.ndarray) -> frozenset[tuple[int, int]]:
    return frozenset(map(tuple, numpy.sort(edges, axis=1).tolist()))
