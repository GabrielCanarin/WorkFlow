# How much of the shape is lost when vertices become one: every vertex remembers the planes of the
# faces it stood for, and the place that suits those of several at once is the least bad for all.
from dataclasses import dataclass, replace
from typing import Self

import numpy

from .polylines import point_tree
from .surface_topology import cross, face_normals, quad_vertex_normals, surface_edges, unit

# A border counts as a wall across the surface, this much heavier than the surface itself.
_BORDER = 3.0
# How much heavier the corners of the shape are than its walls. The two of a thin sheet are so close
# that they would be one for the price of a single row, and nobody would draw them so.
_SHARP_HOLD = 12.0
# A row the user asked for holds as a wall too.
_ROW = 10.0
# A face belongs to the first of this many vertices that is on its side of a thin wall.
_NEAREST = 6


@dataclass(frozen=True)
class Shape:
    # The faces of the surface the quads lie on, which are far smaller than the quads: the vertex
    # each one belongs to, a place of it, the way it faces and its area.
    owner: numpy.ndarray
    places: numpy.ndarray
    normals: numpy.ndarray
    areas: numpy.ndarray

    @classmethod
    def of(
        cls,
        vertices: numpy.ndarray,
        facing: numpy.ndarray,
        laid: numpy.ndarray,
        triangles: numpy.ndarray,
        shown: numpy.ndarray,
    ) -> Self:
        # The vertices are on the `laid` points of the surface, and its shape is the `shown` ones.
        ways, _ = face_normals(laid, triangles)
        normals, areas = face_normals(shown, triangles)
        tree = point_tree(vertices)
        owner = numpy.array(
            [
                next(
                    (
                        index
                        for _, index, _ in tree.find_n(place, _NEAREST)
                        if facing[index] @ way > 0
                    ),
                    -1,
                )
                for place, way in zip(laid[triangles].mean(axis=1).tolist(), ways, strict=True)
            ]
        )
        kept = owner >= 0
        places = shown[triangles].mean(axis=1)
        return cls(owner[kept], places[kept], normals[kept], areas[kept])

    def scaled(self, size: float) -> Self:
        return replace(self, places=self.places * size, areas=self.areas * size**2)


@dataclass
class Quadrics:
    # For each vertex, the sum of its planes and the area they stand for.
    forms: numpy.ndarray
    areas: numpy.ndarray

    @classmethod
    def of(
        cls,
        points: numpy.ndarray,
        quads: numpy.ndarray,
        weights: numpy.ndarray,
        rows: numpy.ndarray | None = None,
    ) -> Self:
        # `weights` is how much the shape matters at each vertex, and `rows` are edges to keep in
        # their line.
        forms, areas = numpy.zeros((len(points), 4, 4)), numpy.zeros(len(points))
        for corner in range(4):
            here = points[quads[:, corner]]
            after = points[quads[:, (corner + 1) % 4]] - here
            before = points[quads[:, corner - 1]] - here
            normals = cross(after, before)
            area = numpy.linalg.norm(normals, axis=1) / 4
            numpy.add.at(forms, quads[:, corner], _planes(unit(normals), here, area))
            numpy.add.at(areas, quads[:, corner], area)
        edges = surface_edges(quads)
        first, second = points[edges.border].transpose(1, 0, 2)
        corners = points[quads[edges.border_face]]
        normals = cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])
        along = second - first
        walls = _planes(unit(cross(along, normals)), first, _BORDER * (along**2).sum(axis=1))
        for end in range(2):
            numpy.add.at(forms, edges.border[:, end], walls)
        if rows is not None and len(rows):
            along = points[rows[:, 1]] - points[rows[:, 0]]
            facing = quad_vertex_normals(points, quads)[rows].sum(axis=1)
            walls = _planes(
                unit(cross(along, facing)), points[rows[:, 0]], _ROW * (along**2).sum(axis=1)
            )
            for end in range(2):
                numpy.add.at(forms, rows[:, end], walls)
        held = weights * (1 + _SHARP_HOLD * _sharpness(points, quads) ** 2)
        return cls(forms * held[:, None, None], areas * weights)

    def add(self, shape: Shape, weights: numpy.ndarray) -> None:
        planes = _planes(shape.normals, shape.places, shape.areas * weights[shape.owner])
        numpy.add.at(self.forms, shape.owner, planes)

    def gathered(self, groups: tuple[numpy.ndarray, ...]) -> Self:
        # The first vertices of each group as one, then the second ones and so on.
        return type(self)(
            sum(self.forms[group] for group in groups), sum(self.areas[group] for group in groups)
        )

    def merged(self, kept: numpy.ndarray, gone: numpy.ndarray, into: numpy.ndarray) -> Self:
        # Every one kept with those gone `into` its place in the list.
        together = self.gathered((kept,))
        numpy.add.at(together.forms, into, self.forms[gone])
        numpy.add.at(together.areas, into, self.areas[gone])
        return together

    def best_places(self, near: numpy.ndarray, hold: float) -> tuple[numpy.ndarray, numpy.ndarray]:
        # Where to put the vertices and what is lost. `hold` keeps them `near` where the planes
        # leave them free.
        firm = hold * self.areas
        wanted = firm[:, None] * near - self.forms[:, :3, 3]
        places = numpy.linalg.solve(
            self.forms[:, :3, :3] + firm[:, None, None] * numpy.eye(3), wanted[:, :, None]
        )[:, :, 0]
        return places, self.loss(places)

    def loss(self, places: numpy.ndarray) -> numpy.ndarray:
        whole = numpy.column_stack((places, numpy.ones(len(places))))
        return numpy.maximum(numpy.einsum("ni,nij,nj->n", whole, self.forms, whole), 0)

    def join(self, kept: numpy.ndarray, gone: numpy.ndarray) -> None:
        numpy.add.at(self.forms, kept, self.forms[gone])
        numpy.add.at(self.areas, kept, self.areas[gone])

    def hand_over(self, gone: numpy.ndarray, places: numpy.ndarray, new: numpy.ndarray) -> None:
        # What vertices that go knew is shared among the `new` ones, added at the end: each gives
        # to the nearest, and one left without takes from the nearest.
        first = len(self.areas)
        self.forms = numpy.concatenate((self.forms, numpy.zeros((len(new), 4, 4))))
        self.areas = numpy.concatenate((self.areas, numpy.zeros(len(new))))
        if not len(gone) or not len(new):
            return
        apart = numpy.linalg.norm(places[:, None] - new[None], axis=2)
        links = numpy.zeros(apart.shape, dtype=bool)
        links[numpy.arange(len(gone)), apart.argmin(axis=1)] = True
        without = numpy.flatnonzero(~links.any(axis=0))
        links[apart[:, without].argmin(axis=0), without] = True
        giver, taker = numpy.nonzero(links)
        share = 1 / links.sum(axis=1)[giver]
        numpy.add.at(self.forms, first + taker, self.forms[gone[giver]] * share[:, None, None])
        numpy.add.at(self.areas, first + taker, self.areas[gone[giver]] * share)


def _sharpness(points: numpy.ndarray, quads: numpy.ndarray) -> numpy.ndarray:
    # From 0 on a flat place: how far the faces around each vertex turn away from the way it faces.
    corners = points[quads]
    normals = unit(cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1]))
    facing = quad_vertex_normals(points, quads)
    turned = 1 - (facing[quads] * normals[:, None]).sum(axis=2)
    sharpness = numpy.zeros(len(points))
    numpy.maximum.at(sharpness, quads.ravel(), turned.ravel())
    return sharpness


def _planes(normals: numpy.ndarray, places: numpy.ndarray, weights: numpy.ndarray) -> numpy.ndarray:
    planes = numpy.column_stack((normals, -(normals * places).sum(axis=1)))
    return weights[:, None, None] * planes[:, :, None] * planes[:, None, :]
