# The parts of a shape, told by its corners and crevices, and the lines between them. A corner that
# stops short of closing around a part is closed over the gap.
import heapq
from collections.abc import Sequence

import numpy
from mathutils.kdtree import KDTree

from .polylines import Line, point_tree, resampled, samples, smoothed
from .surface_lines import walked
from .surface_topology import Surface, connected_labels, neighbour_lists, neighbour_mean

# In quads: how far from a corner the middle of a part is, and the area of the smallest part.
_INSIDE, _SMALLEST = 1.25, 24.0
# In quads: how closely a division is sampled, how near a corner it goes onto it, and the shortest
# one. Then how much its small waves are evened out.
_STEP, _SNAP, _SHORTEST, _BLUR = 0.5, 1.0, 6.0, 6
# The share of a division that runs on a corner. The rest closes a gap.
_BACKED = 0.6
# In quads: half the width of a strip with no room for a row, and from how far a corner is not
# looked for any more.
_STRIP, _FAR = 1.5, 9.0


def divisions(surface: Surface, corners: Sequence[Line], quad: float) -> list[Line]:
    # The longest first.
    places, _ = samples(corners, quad / 4)
    if not len(places):
        return []
    labels = _without_tails(surface, _parts(surface, _away(surface, places, quad), quad), quad)
    if len(numpy.unique(labels)) < 2:
        return []
    tree = point_tree(places)
    found = [_on_corners(line, tree, quad) for line in _between(surface, labels)]
    found = [line for line in found if line is not None and line.length > _SHORTEST * quad]
    return sorted(found, key=lambda line: -line.length)


def _on_corners(line: Line, tree: KDTree, quad: float) -> Line | None:
    # None when it is mostly the closing of a gap.
    even = resampled(line, _STEP * quad)
    hits = [tree.find(place) for place in even.points.tolist()]
    near = numpy.array([away for *_, away in hits]) < _SNAP * quad
    if near.mean() < _BACKED:
        return None
    corner = numpy.array([place[:] for place, *_ in hits])
    moved = numpy.where(near[:, None], corner, even.points)
    if line.closed:
        moved[-1] = moved[0]
    return smoothed(Line(moved, line.closed), _BLUR)


def _away(surface: Surface, places: numpy.ndarray, quad: float) -> numpy.ndarray:
    # Along the surface, so that a corner does not count on the other side of a thin wall.
    points, pairs = surface.points, surface.edges.pairs
    vertices = point_tree(points)
    hits = [vertices.find(place) for place in places.tolist()]
    away = numpy.full(len(points), numpy.inf)
    near = numpy.array([hit[1] for hit in hits])
    numpy.minimum.at(away, near, numpy.array([hit[2] for hit in hits]))
    lengths = numpy.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1)
    before = numpy.full(len(points), numpy.inf)
    while (numpy.minimum(before, _FAR * quad) != numpy.minimum(away, _FAR * quad)).any():
        before = away.copy()
        numpy.minimum.at(away, pairs[:, 0], before[pairs[:, 1]] + lengths)
        numpy.minimum.at(away, pairs[:, 1], before[pairs[:, 0]] + lengths)
    return away


def _parts(surface: Surface, away: numpy.ndarray, quad: float) -> numpy.ndarray:
    count, pairs = len(surface.points), surface.edges.pairs
    inside = away > _INSIDE * quad
    both = pairs[inside[pairs].all(axis=1)]
    labels = connected_labels(count, *both.T)
    areas = numpy.bincount(surface.triangles.ravel(), numpy.repeat(surface.areas / 3, 3), count)
    room = numpy.bincount(labels[inside], areas[inside], count)
    labels[~inside | (room[labels] < _SMALLEST * quad**2)] = -1
    # From the middles towards the corners: two parts meet right on the one between them.
    around = neighbour_lists(count, numpy.concatenate((pairs, surface.edges.border)))
    waiting = [(-away[v], int(v)) for v in numpy.flatnonzero(labels >= 0)]
    heapq.heapify(waiting)
    while waiting:
        _, vertex = heapq.heappop(waiting)
        for other in around[vertex]:
            if labels[other] < 0:
                labels[other] = labels[vertex]
                heapq.heappush(waiting, (-away[other], other))
    return labels


def _without_tails(surface: Surface, labels: numpy.ndarray, quad: float) -> numpy.ndarray:
    # A part that ends in a strip with no room for a row leaves it to those beside it: two
    # divisions so close would cross each other.
    pairs = surface.edges.pairs
    names, own = numpy.unique(labels, return_inverse=True)
    shares = numpy.eye(len(names))[own]
    step = numpy.linalg.norm(surface.points[pairs[:, 0]] - surface.points[pairs[:, 1]], axis=1)
    # Every round spreads by the length of an edge, over both ways along the surface.
    for _ in range(round(2 * (_STRIP * quad / float(step.mean())) ** 2)):
        shares = neighbour_mean(shares, pairs)
    return names[shares.argmax(axis=1)]


def _between(surface: Surface, labels: numpy.ndarray) -> list[Line]:
    points, triangles = surface.points, surface.triangles
    ends = numpy.sort(numpy.stack((triangles, numpy.roll(triangles, -1, axis=1)), axis=2), axis=2)
    pairs, edge_of = numpy.unique(ends.reshape(-1, 2), axis=0, return_inverse=True)
    edge_of = edge_of.reshape(-1, 3)
    crossed = labels[pairs[:, 0]] != labels[pairs[:, 1]]
    through = crossed[edge_of]
    two, three = through.sum(axis=1) == 2, through.all(axis=1)
    middles = numpy.flatnonzero(three) + len(pairs)
    places = numpy.concatenate((points[pairs].mean(axis=1), surface.middles()))
    links = [edge_of[two][through[two]].reshape(-1, 2)]
    links += [numpy.stack((edge_of[three][:, side], middles), axis=1) for side in range(3)]
    return walked(places, numpy.concatenate(links))
