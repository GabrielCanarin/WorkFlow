# Keeps the vertices of the quads that were made on a crease on that crease: the nearest point of
# the surface alone would leave them beside it, on one side or the other.
from collections.abc import Sequence
from dataclasses import dataclass

import numpy

from .polylines import Line, point_tree

# In quads: how close to a line a vertex was made on it, and how finely the lines are looked up.
_ON_LINE, _STEP = 0.06, 0.05
_LOOKED_UP = 8


@dataclass(frozen=True)
class Tracks:
    # Every line twice, with as many points: on the surface the quads were made on and on the one
    # they are laid on.
    made: numpy.ndarray
    laid: numpy.ndarray
    ends: numpy.ndarray

    @classmethod
    def of(cls, made: Sequence[Line], laid: Sequence[Line]) -> "Tracks":
        nothing = numpy.zeros((0, 3))
        return cls(
            numpy.concatenate([nothing, *(line.points for line in made)]),
            numpy.concatenate([nothing, *(line.points for line in laid)]),
            numpy.cumsum([len(line.points) for line in made], dtype=int),
        )

    def riders(self, vertices: numpy.ndarray, quad: float) -> "Riders":
        # The vertices, still where they were made, that are on a line.
        if not len(self.ends):
            return Riders.none()
        made, laid, line_of = self._fine(quad)
        tree = point_tree(made)
        found = [tree.find(place)[1:] for place in vertices.tolist()]
        nearest = numpy.array([index for index, _ in found])
        near = numpy.array([away for _, away in found]) < _ON_LINE * quad
        chosen = numpy.flatnonzero(near)
        return Riders(chosen, laid[nearest[near]], laid, line_of, line_of[nearest[near]])

    def _fine(self, quad: float) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
        made, laid, line_of = [], [], []
        starts = numpy.concatenate(([0], self.ends[:-1]))
        for number, (start, end) in enumerate(zip(starts, self.ends, strict=True)):
            here, there = self.made[start:end], self.laid[start:end]
            longest = numpy.linalg.norm(numpy.diff(there, axis=0), axis=1).max()
            pieces = int(numpy.ceil(longest / (_STEP * quad))) or 1
            wanted = numpy.arange((end - start - 1) * pieces + 1) / pieces
            for points, fine in ((here, made), (there, laid)):
                index = numpy.arange(len(points))
                fine.append(
                    numpy.stack(
                        [numpy.interp(wanted, index, points[:, axis]) for axis in range(3)], axis=1
                    )
                )
            line_of.append(numpy.full(len(wanted), number))
        return numpy.concatenate(made), numpy.concatenate(laid), numpy.concatenate(line_of)


class Riders:
    def __init__(
        self,
        vertices: numpy.ndarray,
        places: numpy.ndarray,
        laid: numpy.ndarray,
        line_of: numpy.ndarray,
        own: numpy.ndarray,
    ) -> None:
        self.vertices = vertices
        self.places = places
        self._laid = laid
        self._line_of = line_of
        self._own = own
        self._tree = point_tree(laid) if len(vertices) else None

    @classmethod
    def none(cls) -> "Riders":
        nothing = numpy.zeros(0, dtype=int)
        return cls(nothing, numpy.zeros((0, 3)), numpy.zeros((0, 3)), nothing, nothing)

    def release(self, vertices: numpy.ndarray) -> None:
        kept = ~vertices[self.vertices]
        self.vertices, self._own = self.vertices[kept], self._own[kept]
        self.places = self.places[kept]

    def start(self, points: numpy.ndarray) -> numpy.ndarray:
        placed = points.copy()
        placed[self.vertices] = self.places
        return placed

    def hold(self, points: numpy.ndarray) -> numpy.ndarray:
        # Each one on the nearest point of its own line, wherever it went.
        if self._tree is None:
            return points
        held = points.copy()
        for vertex, own in zip(self.vertices.tolist(), self._own.tolist(), strict=True):
            for place, index, _ in self._tree.find_n(points[vertex].tolist(), _LOOKED_UP):
                if self._line_of[index] == own:
                    held[vertex] = place
                    break
        return held
