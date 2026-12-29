# Rows that crumpled while the mesh was moved: quads that lie folded back on their neighbour. Such a
# place is handed back as it was before the move, and the rest keeps what it won.
from dataclasses import dataclass

import numpy

from ...services.surface_topology import (
    connected_labels,
    face_normals,
    grown,
    halves,
    quad_across,
    unit,
)
from ..native import NearestPlaces, folded_points
from ..quad_mesh import QuadMesh, edges_of
from .walls import Walls

# As a cosine: two quads side by side that turn more than this from each other.
_FOLDED_BACK = -0.2
_RINGS = (1, 2, 3)
# How much of the way back is tried, and what the ring round the place goes of it.
_WAYS_BACK = (1.0, 0.6)
_BESIDE = 0.4
_SAMPLES = 80000
_CORNER_SAMPLES = 20000
# In quads: samples of the shape farther than this from the crumpled places say nothing about them.
_REACH = 3
# What a place must win, and how much farther from the shape, in quads, it may get by it.
_LESS_FOLDED = 0.7
_FARTHER = 0.3
_FARTHER_ON_AVERAGE = 0.06


def uncrumpled(
    mesh: QuadMesh, before: numpy.ndarray, surface: tuple[numpy.ndarray, numpy.ndarray], quad: float
) -> QuadMesh:
    # `before`: where the vertices were. A thin rim keeps its fold: undoing it leaves the shape.
    beside = _side_by_side(mesh.quads)
    if not len(_folded_back(mesh.points, mesh.quads, beside)[0]):
        return mesh
    points, quads, edges = mesh.points.copy(), mesh.quads, edges_of(mesh.quads)
    samples, walls = _samples(*surface), Walls(quads)
    for ring in _RINGS:
        folded, _ = _folded_back(points, quads, beside)
        if not len(folded):
            break
        chosen = numpy.zeros(len(points), dtype=bool)
        chosen[quads[folded]] = True
        chosen = grown(chosen, quads, ring)
        joined = edges[chosen[edges].all(axis=1)]
        labels = numpy.where(chosen, connected_labels(len(points), *joined.T), -1)
        some = quads[chosen[quads].any(axis=1)][:, :3]
        near = NearestPlaces(points, some)(samples)[3] < _REACH * quad
        judge = _Judge(quads, beside, walls, labels, samples[near], quad)
        points = _handed_back(points, before, chosen, judge)
    return QuadMesh(points, quads)


@dataclass(frozen=True)
class _Marks:
    # For each place, under the number of its first vertex.
    folded_back: numpy.ndarray
    farthest: numpy.ndarray
    average: numpy.ndarray
    crossings: numpy.ndarray
    folds: numpy.ndarray

    def worth(self, was: "_Marks") -> numpy.ndarray:
        return (
            (self.folded_back < _LESS_FOLDED * was.folded_back)
            & (self.farthest <= was.farthest + _FARTHER)
            & (self.average <= was.average + _FARTHER_ON_AVERAGE)
            & (self.crossings <= was.crossings)
            & (self.folds <= was.folds)
        )


@dataclass(frozen=True)
class _Judge:
    quads: numpy.ndarray
    beside: numpy.ndarray
    walls: Walls
    # The place of each vertex, or -1.
    labels: numpy.ndarray
    samples: numpy.ndarray
    quad: float

    def marks(self, points: numpy.ndarray) -> _Marks:
        count, triangles = len(points), halves(self.quads)
        pairs, depth = _folded_back(points, self.quads, self.beside)
        folded_back = self._added(self._place(self.quads[pairs]), 1 + depth)
        _, _, hit, away = NearestPlaces(points, triangles)(self.samples)
        place, away = self._place(triangles[hit]), away / self.quad
        farthest = numpy.zeros(count)
        numpy.maximum.at(farthest, place[place >= 0], away[place >= 0])
        average = self._added(place, away) / numpy.maximum(self._added(place), 1)
        crossings = self._added(self._place(self.quads[self.walls.crossings(points)]))
        folds = self._added(self.labels[folded_points(QuadMesh(points, self.quads))])
        return _Marks(folded_back, farthest, average, crossings, folds)

    def _place(self, vertices: numpy.ndarray) -> numpy.ndarray:
        return self.labels[vertices].max(axis=tuple(range(1, vertices.ndim)), initial=-1)

    def _added(self, place: numpy.ndarray, values: numpy.ndarray | None = None) -> numpy.ndarray:
        known = place >= 0
        values = None if values is None else values[known]
        return numpy.bincount(place[known], values, len(self.labels))


def _handed_back(
    points: numpy.ndarray, before: numpy.ndarray, chosen: numpy.ndarray, judge: _Judge
) -> numpy.ndarray:
    quads, labels = judge.quads, judge.labels
    beside = grown(chosen, quads) & ~chosen
    going = numpy.where(chosen, 1.0, numpy.where(beside, _BESIDE, 0.0))[:, None]
    tries = [points + going * part * (before - points) for part in _WAYS_BACK]
    points, was = points.copy(), judge.marks(points)
    for wanted in tries:
        worth = judge.marks(wanted).worth(was)
        better = chosen & worth[numpy.maximum(labels, 0)]
        if better.any():
            better = grown(better, quads)
            points[better] = wanted[better]
            was = judge.marks(points)
    return points


def _side_by_side(quads: numpy.ndarray) -> numpy.ndarray:
    # The pairs of quads that share an edge.
    sides = numpy.sort(
        numpy.stack((quads, numpy.roll(quads, -1, axis=1)), axis=2).reshape(-1, 2), axis=1
    )
    names = sides[:, 0] * (int(sides.max(initial=0)) + 1) + sides[:, 1]
    order = numpy.argsort(names, kind="stable")
    same = names[order][1:] == names[order][:-1]
    return numpy.stack((order[1:][same] // 4, order[:-1][same] // 4), axis=1)


def _folded_back(
    points: numpy.ndarray, quads: numpy.ndarray, beside: numpy.ndarray
) -> tuple[numpy.ndarray, numpy.ndarray]:
    normals = unit(quad_across(points[quads]))
    alike = (normals[beside[:, 0]] * normals[beside[:, 1]]).sum(axis=1)
    back = alike < _FOLDED_BACK
    return beside[back], -alike[back]


def _samples(points: numpy.ndarray, triangles: numpy.ndarray) -> numpy.ndarray:
    # Places all over the shape, as many as its area asks for, and some of its own vertices.
    chance = numpy.random.default_rng(0)
    corners = points[triangles]
    areas = 2 * face_normals(points, triangles)[1]
    chosen = corners[chance.choice(len(triangles), _SAMPLES, p=areas / areas.sum())]
    shares = chance.dirichlet([1, 1, 1], _SAMPLES)
    count = min(len(points), _CORNER_SAMPLES)
    own = points[chance.choice(len(points), count, replace=False)]
    return numpy.concatenate(((chosen * shares[:, :, None]).sum(axis=1), own))
