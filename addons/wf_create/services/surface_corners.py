# The creases that are real corners of the model, and the quads beside a crease: a row that already
# runs along it slides onto it, so that it does not come out jagged. Elsewhere nothing changes.
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from .polylines import Line, point_tree, resampled, tangents
from .surface_topology import Surface, cross, quad_edges, unit

# In sides of the quads around a vertex: how close a row has to be, and how finely lines are kept.
_REACH, _STEP = 0.7, 0.05
# The cosine between a side of a quad and the crease above which it runs along it.
_ALONG = 0.75
_LOOKED_UP = 8
# A corner turns more than this over so many quads. With no edge on it, the quads would bite into
# the outline of the model.
_CORNER, _BESIDE = math.radians(60), 0.6


def are_corners(lines: Sequence[Line], surface: Surface, quad: float) -> list[bool]:
    tree = surface.tree()
    return [_turn(resampled(line, quad / 2), tree, _BESIDE * quad) > _CORNER for line in lines]


def _turn(line: Line, tree: BVHTree, beside: float) -> float:
    # On an edge the nearest triangle is on either side of it: the way out is between the two.
    facing = numpy.array(
        [
            sum((hit[1] for hit in tree.find_nearest_range(place, beside / 2)), Vector())
            for place in line.points.tolist()
        ]
    )
    aside = beside * unit(cross(tangents(line), facing))
    sides = [
        [tree.find_nearest(place)[1] for place in places.tolist()]
        for places in (line.points + aside, line.points - aside)
    ]
    return float(numpy.median([one.angle(other, 0) for one, other in zip(*sides, strict=True)]))


@dataclass
class Riders:
    # The vertices that stay on a crease, each on its own.
    vertices: numpy.ndarray
    lines: numpy.ndarray
    corners: "Corners"

    def hold(self, points: numpy.ndarray) -> numpy.ndarray:
        held = points.copy()
        for vertex, line in zip(self.vertices.tolist(), self.lines.tolist(), strict=True):
            for place, index, _ in self.corners.tree.find_n(points[vertex].tolist(), _LOOKED_UP):
                if self.corners.line_of[index] == line:
                    held[vertex] = place
                    break
        return held

    def release(self, vertices: numpy.ndarray) -> None:
        kept = ~vertices[self.vertices]
        self.vertices, self.lines = self.vertices[kept], self.lines[kept]


@dataclass(frozen=True)
class Corners:
    ways: numpy.ndarray
    line_of: numpy.ndarray
    tree: KDTree = field(repr=False)

    @classmethod
    def of(cls, lines: Sequence[Line], quad: float) -> "Corners":
        fine = [resampled(line, _STEP * quad) for line in lines]
        nothing = numpy.zeros((0, 3))
        return cls(
            numpy.concatenate([nothing, *(tangents(line) for line in fine)]),
            numpy.repeat(numpy.arange(len(fine)), [len(line.points) for line in fine]),
            point_tree(numpy.concatenate([nothing, *(line.points for line in fine)])),
        )

    def riders(self, points: numpy.ndarray, quads: numpy.ndarray) -> Riders:
        if not len(self.line_of):
            nothing = numpy.zeros(0, dtype=int)
            return Riders(nothing, nothing, self)
        count = len(points)
        found = [self.tree.find(place)[1:] for place in points.tolist()]
        nearest = numpy.array([index for index, _ in found])
        away = numpy.array([distance for _, distance in found])
        line = self.line_of[nearest]
        edges = quad_edges(quads)
        here, there = numpy.concatenate((edges, edges[:, ::-1])).T
        sides = points[there] - points[here]
        lengths = numpy.linalg.norm(sides, axis=1)
        size = numpy.bincount(here, lengths, count) / numpy.maximum(numpy.bincount(here), 1)
        near = away < _REACH * size
        turn = numpy.abs((unit(sides) * self.ways[nearest[here]]).sum(axis=1))
        together = near[here] & near[there] & (line[here] == line[there])
        in_a_row = numpy.zeros(count, dtype=bool)
        in_a_row[here[together & (turn > _ALONG)]] = True
        beaten = numpy.zeros(count, dtype=bool)
        beaten[here[together & (turn < _ALONG) & (away[there] < away[here])]] = True
        chosen = numpy.flatnonzero(near & in_a_row & ~beaten)
        return Riders(chosen, line[chosen], self)
