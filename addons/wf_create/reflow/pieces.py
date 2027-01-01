# A shape of several loose sheets with borders of their own. Two that lie close to each other are
# confused by whatever asks for the nearest place, so they are laid out apart, worked together and
# put back. A left and a right one that match go together.
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property

import numpy
from mathutils.bvhtree import BVHTree

from ..services.surface_topology import connected_labels, counted_edges, face_normals, in_one_place
from .quad_mesh import QuadMesh
from .sound import SAME_PLACE

# In quads: the borders that make a shape one of sheets, and the least that counts as a sheet.
_BORDERS, _SHEET = 8.0, 4.0
# In quads: how far the boxes of a left and a right piece may differ.
_MATCHING = 0.5
# In quads: the room between two pieces and the least a piece gets. A small one is made larger for
# it, so many times at most.
_GAP, _LEAST, _LARGEST_SCALE = 8.0, 24.0, 4.0
# How much wider than a square the pieces are laid out.
_WIDTH = 1.3
# How many places of a piece its quads are compared at.
_PLACES = 400


@dataclass(frozen=True)
class _Layout:
    # For each piece, the first one of the pair it belongs to, how much larger it is laid out and
    # where.
    pair: numpy.ndarray
    scale: numpy.ndarray
    move: numpy.ndarray


@dataclass(frozen=True)
class PiecedMesh:
    mesh: QuadMesh
    # The piece of each quad, and which quad of the given mesh it was.
    piece: numpy.ndarray
    was: numpy.ndarray


class Pieces:
    def __init__(
        self, points: numpy.ndarray, triangles: numpy.ndarray, count: int, middle: float | None
    ) -> None:
        # `middle`: the x between left and right, None for that of these pieces themselves.
        self.points, self.triangles = points, triangles
        # Where a seam splits the mesh there are several points in one place.
        first, place = in_one_place(points, SAME_PLACE)
        self.places, self.corners = points[first], place[triangles]
        self.piece, self._borders = _pieces_of(self.corners)
        # Both ends of every edge on a border.
        self.rims = self.places[self._borders]
        self._areas = face_normals(points, triangles)[1]
        self.areas = numpy.bincount(self.piece, self._areas)
        self.count, self.quad = count, float(numpy.sqrt(self._areas.sum() / count))
        x = points[:, 0]
        self.middle = float((x.min() + x.max()) / 2) if middle is None else middle

    @property
    def mesh(self) -> tuple[numpy.ndarray, numpy.ndarray]:
        return self.points, self.triangles

    @cached_property
    def apart(self) -> bool:
        # Whether it is worked by pieces at all. The pieces of a closed mesh are made one skin.
        borders = numpy.linalg.norm(self.rims[:, 0] - self.rims[:, 1], axis=1).sum()
        sheets = (self._quads_of_each >= _SHEET).sum()
        return bool(borders > _BORDERS * self.quad and sheets > 1)

    @cached_property
    def closed(self) -> numpy.ndarray:
        # By piece, whether it has no border.
        on_border = numpy.zeros(len(self.places), dtype=bool)
        on_border[self._borders] = True
        return numpy.bincount(self.piece, on_border[self.corners].any(axis=1)) == 0

    @property
    def _quads_of_each(self) -> numpy.ndarray:
        return self.areas / self.quad**2

    @cached_property
    def boxes(self) -> tuple[numpy.ndarray, numpy.ndarray]:
        places, piece = self.points[self.triangles].reshape(-1, 3), numpy.repeat(self.piece, 3)
        low = numpy.full((len(self.areas), 3), numpy.inf)
        high = -low
        numpy.minimum.at(low, piece, places)
        numpy.maximum.at(high, piece, places)
        return low, high

    @cached_property
    def layout(self) -> _Layout:
        (low, high), pair = self.boxes, self._pairs()
        own = numpy.maximum(self._quads_of_each, 1e-9)
        scale = numpy.clip(numpy.sqrt(_LEAST / own), 1, _LARGEST_SCALE)
        move, room = numpy.zeros((len(pair), 3)), _GAP * self.quad
        firsts = numpy.unique(pair)
        boxes = high[firsts] - low[firsts] + room
        width = numpy.sqrt(sum(boxes[:, 1] * boxes[:, 2])) * _WIDTH
        along = up = row = 0.0
        # The highest first, one row above the other.
        together = _members(pair, len(pair))
        for first in sorted(firsts, key=lambda i: -(high[i, 2] - low[i, 2]) * scale[i]):
            both = together[first]
            larger = scale[both].max()
            size = (high[first] - low[first]) * larger + room
            if along and along + size[1] > width:
                along, up, row = 0.0, up + row, 0.0
            for each in both:
                scale[each] = larger
                # Scaled round the middle both sides move alike.
                move[each] = (
                    self.middle - larger * self.middle,
                    along - larger * low[first, 1],
                    up - larger * low[first, 2],
                )
            along, row = along + size[1], max(row, size[2])
        return _Layout(pair, scale, move)

    def _pairs(self) -> numpy.ndarray:
        # The same box on the other side.
        low, high = self.boxes
        pair, near = numpy.arange(len(low)), _MATCHING * self.quad
        by_height = numpy.argsort(low[:, 2])
        heights = low[by_height, 2]
        for i in numpy.argsort(-self.areas):
            if pair[i] != i or low[i, 0] <= self.middle <= high[i, 0]:
                continue
            start, end = numpy.searchsorted(heights, (low[i, 2] - near, low[i, 2] + near))
            others = numpy.sort(by_height[start : end + 1])
            others = others[(others > i) & (pair[others] == others)]
            off = numpy.concatenate(
                (
                    low[others, 1:] - low[i, 1:],
                    high[others, 1:] - high[i, 1:],
                    low[others, :1] + high[i, 0] - 2 * self.middle,
                    high[others, :1] + low[i, 0] - 2 * self.middle,
                ),
                axis=1,
            )
            fits = others[numpy.abs(off).max(axis=1) < near]
            if len(fits):
                pair[fits[0]] = i
        return pair

    @cached_property
    def _own(self) -> tuple[numpy.ndarray, numpy.ndarray]:
        corners = numpy.stack((numpy.repeat(self.piece, 3), self.triangles.ravel()), axis=1)
        own, triangles = numpy.unique(corners, axis=0, return_inverse=True)
        return own, triangles.reshape(-1, 3)

    @property
    def own_points(self) -> tuple[numpy.ndarray, numpy.ndarray]:
        # Every piece has points of its own: which piece, and which point of the mesh.
        piece, point = self._own[0].T
        return piece, point

    @cached_property
    def laid_out(self) -> tuple[numpy.ndarray, numpy.ndarray]:
        piece, point = self.own_points
        return self.moved(self.points[point], piece), self._own[1]

    def moved(self, places: numpy.ndarray, piece: numpy.ndarray | int) -> numpy.ndarray:
        # To where the piece of each place, or of all of them, is laid out.
        return places * self.layout.scale[piece, None] + self.layout.move[piece]

    def put_back(self, mesh: QuadMesh) -> PiecedMesh:
        piece = piece_under(mesh, *self.laid_out, self.piece)
        scale, move = self.layout.scale[piece, None], self.layout.move[piece]
        back = QuadMesh((mesh.points - move) / scale, mesh.quads)
        return PiecedMesh(back, piece[mesh.quads[:, 0]], numpy.arange(len(mesh.quads)))

    def both_alike(self, given: PiecedMesh) -> PiecedMesh:
        # Of a left and a right piece that match, the one whose quads come closer to its shape, on
        # both sides.
        random = numpy.random.default_rng(1)
        stays, turned = numpy.ones(len(given.piece), dtype=bool), [numpy.zeros(0, dtype=int)]
        other = numpy.arange(len(self.areas))
        quads_of = _members(given.piece, len(other))
        for one, two in self._matching():
            nearer = self._away(given.mesh, quads_of[one], one, random) <= self._away(
                given.mesh, quads_of[two], two, random
            )
            better, worse = (one, two) if nearer else (two, one)
            stays[quads_of[worse]] = False
            turned.append(quads_of[better])
            other[better] = worse
        was, images = numpy.flatnonzero(stays), numpy.concatenate(turned)
        points, quads = given.mesh.points, given.mesh.quads
        mirrored = points * [-1, 1, 1] + [2 * self.middle, 0, 0]
        faces = numpy.concatenate((quads[was], quads[images][:, ::-1] + len(points)))
        used, faces = numpy.unique(faces, return_inverse=True)
        mesh = QuadMesh(numpy.concatenate((points, mirrored))[used], faces.reshape(-1, 4))
        piece = numpy.concatenate((given.piece[was], other[given.piece[images]]))
        return PiecedMesh(mesh, piece, numpy.concatenate((was, images)))

    def _matching(self) -> Iterator[tuple[int, int]]:
        pair = self.layout.pair
        for both in _members(pair, len(pair)):
            if len(both) == 2:
                yield tuple(both.tolist())

    @cached_property
    def triangles_of(self) -> list[numpy.ndarray]:
        return _members(self.piece, len(self.areas))

    def _away(
        self, mesh: QuadMesh, own: numpy.ndarray, piece: int, random: numpy.random.Generator
    ) -> float:
        # The mean way from the shape of a piece to its quads.
        quads = mesh.quads[own]
        if not len(quads):
            return numpy.inf
        triangles = self.triangles_of[piece]
        shares = self._areas[triangles] / self._areas[triangles].sum()
        chosen = random.choice(triangles, _PLACES, p=shares)
        weights = random.dirichlet((1, 1, 1), _PLACES)[:, :, None]
        places = (self.points[self.triangles[chosen]] * weights).sum(axis=1)
        tree = BVHTree.FromPolygons(mesh.points.tolist(), quads.tolist())
        return numpy.mean([min(tree.find_nearest(x)[3], self.quad) for x in places.tolist()])

    def groups(self, most: int) -> list[tuple[numpy.ndarray, float]]:
        # The pieces of at most so many groups and the share of the quads each group gets, a left
        # and a right piece together. The pair with the most work goes where there is least so far.
        # The work grows with the surface and with how finely it is drawn.
        pair, scale = self.layout.pair, self.layout.scale
        share = self.areas * scale**2
        share = share / share.sum()
        work = share + numpy.bincount(self.piece, minlength=len(pair)) / len(self.piece)
        firsts = numpy.unique(pair)
        of_pair = numpy.bincount(pair, work)[firsts]
        groups, load = [[] for _ in range(most)], numpy.zeros(most)
        for each in numpy.argsort(-of_pair):
            least = int(load.argmin())
            groups[least].append(firsts[each])
            load[least] += of_pair[each]
        chosen = [numpy.isin(pair, group) for group in groups if group]
        return [(numpy.flatnonzero(own), float(share[own].sum())) for own in chosen]

    def without(self, pieces: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
        return self.only(numpy.setdiff1d(self.piece, pieces))

    def only(self, pieces: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
        used, triangles = numpy.unique(
            self.triangles[numpy.isin(self.piece, pieces)], return_inverse=True
        )
        return self.points[used], triangles.reshape(-1, 3)


def piece_under(
    mesh: QuadMesh, points: numpy.ndarray, triangles: numpy.ndarray, piece: numpy.ndarray
) -> numpy.ndarray:
    # By vertex. Each connected part of the quads goes with the piece it lies on.
    tree = BVHTree.FromPolygons(points.tolist(), triangles.tolist())
    beside = numpy.concatenate((mesh.quads[:, :2], mesh.quads[:, 1:3], mesh.quads[:, 2:]))
    part = connected_labels(len(mesh.points), *beside.T)
    at = numpy.array([piece[tree.find_nearest(x)[2]] for x in mesh.points.tolist()])
    return _most_common(at, part)


def _pieces_of(corners: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The connected piece of each triangle, and every edge on a border.
    beside = numpy.concatenate((corners[:, :2], corners[:, 1:]))
    label = connected_labels(int(corners.max()) + 1, *beside.T)
    piece = numpy.unique(label[corners[:, 0]], return_inverse=True)[1]
    edges, uses = counted_edges(corners)
    return piece, edges[(uses == 1) & (edges[:, 0] != edges[:, 1])]


def _members(groups: numpy.ndarray, count: int) -> list[numpy.ndarray]:
    # For each of so many groups the numbers of what is in it.
    ends = numpy.bincount(groups, minlength=count).cumsum()
    return numpy.split(numpy.argsort(groups, kind="stable"), ends[:-1])


def _most_common(values: numpy.ndarray, groups: numpy.ndarray) -> numpy.ndarray:
    # For each value the one its group has most of, the smallest of those it has as many of.
    base = int(values.max()) + 1
    numbers, counts = numpy.unique(groups * base + values, return_counts=True)
    group, value = numpy.divmod(numbers, base)
    order = numpy.lexsort((value, -counts, group))
    named, first = numpy.unique(group[order], return_index=True)
    return value[order][first][numpy.searchsorted(named, groups)]
