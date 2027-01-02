# A surface as arrays: its triangles, the edges between them, normals, neighbours and parts.
import contextlib
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from typing import Self

import numpy
from mathutils.bvhtree import BVHTree

from . import native

# As a cosine: a wall that turns more from a place is not the one the place is on.
SAME_SIDE = 0.2
# Of a blur: how many rounds at most, and an edge that is no shorter to it.
_MOST_ROUNDS, _NO_LENGTH = 1000.0, 1e-30
# As a share of the size of a mesh: vertices this close are one.
_ONE_PLACE = 1e-6


@dataclass(frozen=True)
class Edges:
    # Edges between two triangles, with the triangle on each side and the corner it starts from.
    pairs: numpy.ndarray
    left: numpy.ndarray
    right: numpy.ndarray
    left_corner: numpy.ndarray
    right_corner: numpy.ndarray
    # Edges with a triangle on one side only.
    border: numpy.ndarray
    border_face: numpy.ndarray
    border_corner: numpy.ndarray


def surface_edges(faces: numpy.ndarray) -> Edges:
    pairs = numpy.sort(half_edges(faces), axis=1)
    pairs = pairs.astype(numpy.int64)
    names = pairs[:, 0] * (pairs.max(initial=0) + 1) + pairs[:, 1]
    order = numpy.argsort(names, kind="stable")
    pairs = pairs[order]
    same = (pairs[1:] == pairs[:-1]).all(axis=1)
    # Among three or more faces on one edge there are no two sides: it is left out.
    around = numpy.concatenate(([False], same, [False]))
    first = numpy.flatnonzero(same & ~around[:-2] & ~around[2:])
    lonely = ~(around[:-1] | around[1:])[: len(pairs)]
    sides = faces.shape[1]
    left, right, alone = order[first], order[first + 1], order[lonely]
    return Edges(
        pairs[first],
        left // sides,
        right // sides,
        left % sides,
        right % sides,
        pairs[lonely],
        alone // sides,
        alone % sides,
    )


@dataclass(frozen=True)
class Surface:
    points: numpy.ndarray
    triangles: numpy.ndarray
    edges: Edges
    normals: numpy.ndarray
    areas: numpy.ndarray

    @classmethod
    def of(cls, points: numpy.ndarray, triangles: numpy.ndarray) -> Self:
        edges = surface_edges(triangles)
        return cls(points, triangles, edges, *face_normals(points, triangles))

    def moved(self, points: numpy.ndarray) -> Self:
        normals = face_normals(points, self.triangles)
        return type(self)(points, self.triangles, self.edges, *normals)

    def middles(self) -> numpy.ndarray:
        return self.points[self.triangles].mean(axis=1)

    def tree(self) -> "Walls":
        return triangle_tree(self.points, self.triangles)


def half_edges(triangles: numpy.ndarray) -> numpy.ndarray:
    return numpy.stack((triangles, numpy.roll(triangles, -1, axis=1)), axis=2).reshape(-1, 2)


def cross(first: numpy.ndarray, second: numpy.ndarray) -> numpy.ndarray:
    # numpy.cross spends most of its time on the axes it supports.
    (a, b, c), (d, e, f) = first.T, second.T
    return numpy.stack((b * f - c * e, c * d - a * f, a * e - b * d), axis=1)


def unit(vectors: numpy.ndarray) -> numpy.ndarray:
    return vectors / (numpy.linalg.norm(vectors, axis=1)[:, None] + 1e-20)


class Walls:
    # The triangles of a surface, to look for what is near: Blender's own tree, made once somebody
    # asks for it, and the same search over many places at once.
    def __init__(self, points: numpy.ndarray, triangles: numpy.ndarray) -> None:
        self._points, self._triangles = numpy.array(points), numpy.array(triangles)

    @cached_property
    def tree(self) -> BVHTree:
        return BVHTree.FromPolygons(
            self._points.tolist(), self._triangles.tolist(), all_triangles=True
        )

    @cached_property
    def find_nearest(self) -> Callable[..., tuple]:
        return self.tree.find_nearest

    @cached_property
    def find_nearest_range(self) -> Callable[..., list[tuple]]:
        return self.tree.find_nearest_range

    @cached_property
    def ray_cast(self) -> Callable[..., tuple]:
        return self.tree.ray_cast

    def overlap(self, other: "Walls") -> list[tuple[int, int]]:
        return self.tree.overlap(other.tree)

    def nearest(
        self, places: numpy.ndarray, facing: numpy.ndarray | None = None, reach: float = 0.0
    ) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]:
        # For each place what `nearest_facing` gives: where, the way the wall faces there, its
        # triangle and how far it is.
        if native.LIBRARY and len(self._triangles):
            found = self._search(places, facing, reach, SAME_SIDE)
            if (found[2] >= 0).all():
                return found
        ways = [None] * len(places) if facing is None else facing.tolist()
        hits = [
            nearest_facing(self, place, ahead, reach)
            for place, ahead in zip(places.tolist(), ways, strict=True)
        ]
        found, ways, faces, away = (numpy.array([hit[at] for hit in hits]) for at in range(4))
        return found.reshape(-1, 3), ways.reshape(-1, 3), faces.astype(numpy.int64), away

    def cast(
        self, places: numpy.ndarray, ways: numpy.ndarray, reach: float
    ) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
        # Looks from each place that way, no further than `reach`: the way the wall faces there,
        # whether there is one, and how far it is.
        if native.LIBRARY and len(self._triangles):
            return self._search.cast(places, ways, reach)
        facing, away = numpy.zeros((len(places), 3), dtype=numpy.float32), numpy.zeros(len(places))
        met = numpy.zeros(len(places), dtype=bool)
        for at, (place, way) in enumerate(zip(places.tolist(), ways.tolist(), strict=True)):
            hit = self.ray_cast(place, way, reach)
            if hit[0] is not None:
                facing[at], met[at], away[at] = hit[1], True, hit[3]
        return facing, met, away

    @contextlib.contextmanager
    def beside(self) -> Iterator[None]:
        # Meanwhile makes what `nearest` and `cast` search in.
        with ThreadPoolExecutor(1) as other:
            if native.LIBRARY and len(self._triangles):
                other.submit(lambda: self._search)
            yield

    @cached_property
    def _search(self) -> native.NearestSearch:
        return native.NearestSearch(self._points, self._triangles)


def triangle_tree(points: numpy.ndarray, triangles: numpy.ndarray) -> Walls:
    return Walls(points, triangles)


def nearest_on(tree: Walls, place: list[float], near: float) -> tuple:
    # What find_nearest gives, in less than half the time when it is this `near`.
    hit = tree.find_nearest(place, near)
    return hit if hit[0] is not None else tree.find_nearest(place)


def nearest_facing(
    surface: Walls, place: list[float], facing: list[float] | None, reach: float
) -> tuple:
    # The nearest hit of the surface, on the wall that faces the same way when there is one.
    hit = nearest_on(surface, place, reach / 2)
    if facing is None or hit[1].dot(facing) > SAME_SIDE:
        return hit
    # There are few places close by and many far away, and one found close by is the nearest.
    for near in (reach / 4, reach / 2, reach):
        beside = [
            other
            for other in surface.find_nearest_range(place, near)
            if other[1].dot(facing) > SAME_SIDE
        ]
        if beside:
            return min(beside, key=lambda other: other[3])
    return hit


def face_normals(
    points: numpy.ndarray, triangles: numpy.ndarray
) -> tuple[numpy.ndarray, numpy.ndarray]:
    a, b, c = (points[triangles[:, corner]] for corner in range(3))
    normals = cross(b - a, c - a)
    double_area = numpy.linalg.norm(normals, axis=1)
    return normals / numpy.maximum(double_area, 1e-30)[:, None], double_area / 2


def vertex_sum(count: int, indices: numpy.ndarray, values: numpy.ndarray) -> numpy.ndarray:
    # The values that go to each vertex added up, one column at a time.
    if native.LIBRARY:
        return native.summed(count, indices, values)
    columns = [numpy.bincount(indices, column, count) for column in values.T]
    return numpy.stack(columns, axis=1)


def neighbour_mean(values: numpy.ndarray, pairs: numpy.ndarray) -> numpy.ndarray:
    if native.LIBRARY:
        return native.mean_beside(values, pairs)
    count = len(values)
    first, second = pairs.T
    degree = numpy.bincount(first, minlength=count) + numpy.bincount(second, minlength=count)
    total = vertex_sum(count, first, values[second]) + vertex_sum(count, second, values[first])
    return numpy.where(degree[:, None] > 0, total / numpy.maximum(degree, 1)[:, None], values)


def blur_rounds(width: float, edge: float) -> float:
    # How often the mean of the neighbours is taken to blur over so much, with edges so long. A
    # shape with large flat faces beside tiny ones asks for thousands, which change little more.
    return min(2 * (width / max(edge, _NO_LENGTH)) ** 2, _MOST_ROUNDS)


def neighbour_rows(count: int, pairs: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Where the neighbours of each vertex start, and all of them.
    source = numpy.concatenate((pairs[:, 0], pairs[:, 1]))
    target = numpy.concatenate((pairs[:, 1], pairs[:, 0]))
    order = numpy.argsort(source, kind="stable")
    return numpy.searchsorted(source[order], numpy.arange(count + 1)), target[order]


def neighbour_lists(count: int, pairs: numpy.ndarray) -> list[list[int]]:
    start, target = (row.tolist() for row in neighbour_rows(count, pairs))
    return [target[start[vertex] : start[vertex + 1]] for vertex in range(count)]


def grown(chosen: numpy.ndarray, pairs: numpy.ndarray, rounds: int = 1) -> numpy.ndarray:
    chosen = chosen.copy()
    for _ in range(rounds):
        chosen[pairs[chosen[pairs].any(axis=1)]] = True
    return chosen


def connected_labels(count: int, first: numpy.ndarray, second: numpy.ndarray) -> numpy.ndarray:
    # The smallest index reachable from each one.
    label = numpy.arange(count)
    while True:
        one, other = label[first], label[second]
        apart = one != other
        if not apart.any():
            return label
        numpy.minimum.at(label, numpy.maximum(one, other)[apart], numpy.minimum(one, other)[apart])
        while True:
            shorter = label[label]
            if (shorter == label).all():
                break
            label = shorter


def connected(count: int, pairs: Sequence[tuple[int, int]]) -> numpy.ndarray:
    first, second = numpy.array(pairs, dtype=numpy.int64).reshape(-1, 2).T
    return connected_labels(count, first, second)


def told_apart(cells: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Of rows of three whole numbers the first of each kind, and which kind every row is.
    if native.LIBRARY:
        return native.told_apart(cells)
    _, first, same = numpy.unique(cells, axis=0, return_index=True, return_inverse=True)
    return first, same.reshape(-1)


def joined(points: numpy.ndarray, triangles: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The same surface where vertices in one place are one.
    first, same = in_one_place(points, _ONE_PLACE)
    return points[first], same[triangles]


def in_one_place(points: numpy.ndarray, share: float) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The first point of every place, and the place of every point. Points this near, as a share of
    # the longest side of the mesh, are in one place.
    low = points.min(axis=0)
    size = max(float((points.max(axis=0) - low).max()), 1e-30) * share
    return told_apart(numpy.round((points - low) / size).astype(numpy.int64))


def counted_edges(faces: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Every edge once, and how many faces it has. One number for each edge sorts faster than two.
    first, second = half_edges(faces).T.astype(numpy.int64)
    count = int(faces.max()) + 1 if len(faces) else 1
    keys = numpy.minimum(first, second) * count + numpy.maximum(first, second)
    keys, uses = numpy.unique(keys, return_counts=True)
    return numpy.stack(numpy.divmod(keys, count), axis=1), uses


def quad_edges(quads: numpy.ndarray) -> numpy.ndarray:
    return counted_edges(quads)[0]


def quad_vertex_normals(points: numpy.ndarray, quads: numpy.ndarray) -> numpy.ndarray:
    if native.exact(points):
        return native.quad_vertex_normals(points, quads)
    normals = quad_across(points[quads])
    return unit(vertex_sum(len(points), quads.ravel(), numpy.repeat(normals, 4, axis=0)))


def corner_shape(corners: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The normal of each quad and the sine of its corners, below zero where one is folded.
    if native.exact(corners):
        return native.corner_shape(corners)
    normals = unit(quad_across(corners))
    ahead = corners[:, [1, 2, 3, 0]] - corners
    length = numpy.sqrt(numpy.einsum("nij,nij->ni", ahead, ahead))
    turns = [cross(ahead[:, corner - 1], ahead[:, corner]) for corner in range(4)]
    turns = numpy.einsum("inj,nj->ni", numpy.stack(turns), normals)
    return normals, turns / numpy.maximum(length * length[:, [3, 0, 1, 2]], 1e-20)


def halves(quads: numpy.ndarray) -> numpy.ndarray:
    # The two triangles of every quad.
    return numpy.concatenate((quads[:, :3], quads[:, [0, 2, 3]]))


def quad_across(corners: numpy.ndarray) -> numpy.ndarray:
    # As long as two times its area.
    return cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])


def outline_of(quads: Iterable[Sequence[int]]) -> list[int] | None:
    # The vertices around a patch, or None when they are not one whole ring: quads that face the
    # other way, or more than two at an edge, leave none.
    pairs = [side for quad in quads for side in zip(quad, (*quad[1:], quad[0]), strict=True)]
    sides = set(pairs)
    rim = [(start, end) for start, end in sides if (end, start) not in sides]
    following = dict(rim)
    whole = len(sides) == len(pairs) and len(following) == len(rim)
    if not rim or not whole or set(following) != set(following.values()):
        return None
    outline = [min(following)]
    while (after := following[outline[-1]]) != outline[0]:
        outline.append(after)
    return outline if len(outline) == len(following) else None
