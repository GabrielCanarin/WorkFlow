# A shape of several loose sheets with borders of their own. Two that lie close to each other are
# confused by whatever asks for the nearest place, so they are laid out apart, worked together and
# put back. A left and a right one that match go together.
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property

import numpy
from mathutils.bvhtree import BVHTree

from ..services.surface_topology import connected_labels, counted_edges, face_normals
from .quad_mesh import QuadMesh

# As a share of the size of the shape: places this close are one.
_SAME_PLACE = 1e-6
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
        self.places, self.corners = _each_place_once(points, triangles)
        self.piece, self._borders = _pieces_of(self.corners)
        # Both ends of every edge on a border.
        self.rims = self.places[self._borders]
        self._areas = face_normals(points, triangles)[1]
        self.areas = numpy.bincount(self.piece, self._areas)
        self.quad = float(numpy.sqrt(self._areas.sum() / count))
        x = points[:, 0]
        self.middle = float((x.min() + x.max()) / 2) if middle is None else middle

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
    def _boxes(self) -> tuple[numpy.ndarray, numpy.ndarray]:
        places, piece = self.points[self.triangles].reshape(-1, 3), numpy.repeat(self.piece, 3)
        low = numpy.full((len(self.areas), 3), numpy.inf)
        high = -low
        numpy.minimum.at(low, piece, places)
        numpy.maximum.at(high, piece, places)
        return low, high

    @cached_property
    def layout(self) -> _Layout:
        (low, high), pair = self._boxes, self._pairs()
        own = numpy.maximum(self._quads_of_each, 1e-9)
        scale = numpy.clip(numpy.sqrt(_LEAST / own), 1, _LARGEST_SCALE)
        move, room = numpy.zeros((len(pair), 3)), _GAP * self.quad
        firsts = numpy.unique(pair)
        boxes = high[firsts] - low[firsts] + room
        width = numpy.sqrt(sum(boxes[:, 1] * boxes[:, 2])) * _WIDTH
        along = up = row = 0.0
        # The highest first, one row above the other.
        for first in sorted(firsts, key=lambda i: -(high[i, 2] - low[i, 2]) * scale[i]):
            both = numpy.flatnonzero(pair == first)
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
        low, high = self._boxes
        pair, near = numpy.arange(len(low)), _MATCHING * self.quad
        for i in numpy.argsort(-self.areas):
            if pair[i] != i or low[i, 0] <= self.middle <= high[i, 0]:
                continue
            off = numpy.concatenate(
                (
                    low[:, 1:] - low[i, 1:],
                    high[:, 1:] - high[i, 1:],
                    low[:, :1] + high[i, 0] - 2 * self.middle,
                    high[:, :1] + low[i, 0] - 2 * self.middle,
                ),
                axis=1,
            )
            fits = (numpy.abs(off).max(axis=1) < near) & (pair == numpy.arange(len(pair)))
            fits[: i + 1] = False
            if fits.any():
                pair[numpy.flatnonzero(fits)[0]] = i
        return pair

    @cached_property
    def laid_out(self) -> tuple[numpy.ndarray, numpy.ndarray]:
        # Every piece has points of its own.
        corners = numpy.stack((numpy.repeat(self.piece, 3), self.triangles.ravel()), axis=1)
        own, triangles = numpy.unique(corners, axis=0, return_inverse=True)
        piece, point = own.T
        scale, move = self.layout.scale[piece, None], self.layout.move[piece]
        return self.points[point] * scale + move, triangles.reshape(-1, 3)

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
        for one, two in self._matching():
            nearer = self._away(given, one, random) <= self._away(given, two, random)
            better, worse = (one, two) if nearer else (two, one)
            stays[given.piece == worse] = False
            turned.append(numpy.flatnonzero(given.piece == better))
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
        firsts, sizes = numpy.unique(pair, return_counts=True)
        for first in firsts[sizes == 2]:
            yield tuple(numpy.flatnonzero(pair == first).tolist())

    def _away(self, given: PiecedMesh, piece: int, random: numpy.random.Generator) -> float:
        # The mean way from the shape of a piece to its quads.
        quads = given.mesh.quads[given.piece == piece]
        if not len(quads):
            return numpy.inf
        own = numpy.flatnonzero(self.piece == piece)
        chosen = random.choice(own, _PLACES, p=self._areas[own] / self._areas[own].sum())
        weights = random.dirichlet((1, 1, 1), _PLACES)[:, :, None]
        places = (self.points[self.triangles[chosen]] * weights).sum(axis=1)
        tree = BVHTree.FromPolygons(given.mesh.points.tolist(), quads.tolist())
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
        of_pair = numpy.array([work[pair == first].sum() for first in firsts])
        groups, load = [[] for _ in range(most)], numpy.zeros(most)
        for each in numpy.argsort(-of_pair):
            least = int(load.argmin())
            groups[least].append(firsts[each])
            load[least] += of_pair[each]
        chosen = [numpy.isin(pair, group) for group in groups if group]
        return [(numpy.flatnonzero(own), float(share[own].sum())) for own in chosen]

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


def _each_place_once(
    points: numpy.ndarray, triangles: numpy.ndarray
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Where a seam splits the mesh there are several points in one place.
    cells = numpy.round((points - points.min(axis=0)) / (_size(points) * _SAME_PLACE))
    _, place = numpy.unique(cells.astype(numpy.int64), axis=0, return_inverse=True)
    place = place.ravel()
    places = numpy.zeros((int(place.max()) + 1, 3))
    places[place] = points
    return places, place[triangles]


def _pieces_of(corners: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The connected piece of each triangle, and every edge on a border.
    beside = numpy.concatenate((corners[:, :2], corners[:, 1:]))
    label = connected_labels(int(corners.max()) + 1, *beside.T)
    piece = numpy.unique(label[corners[:, 0]], return_inverse=True)[1]
    edges, uses = counted_edges(corners)
    return piece, edges[(uses == 1) & (edges[:, 0] != edges[:, 1])]


def _most_common(values: numpy.ndarray, groups: numpy.ndarray) -> numpy.ndarray:
    # For each value the one its group has most of, the smallest of those it has as many of.
    base = int(values.max()) + 1
    numbers, counts = numpy.unique(groups * base + values, return_counts=True)
    group, value = numpy.divmod(numbers, base)
    order = numpy.lexsort((value, -counts, group))
    named, first = numpy.unique(group[order], return_index=True)
    return value[order][first][numpy.searchsorted(named, groups)]


def _size(points: numpy.ndarray) -> float:
    return float(numpy.ptp(points, axis=0).max())
