# The quads of a mesh that go through each other.
from collections.abc import Set as AbstractSet

import numpy
from mathutils.bvhtree import BVHTree

from .surface_topology import connected_labels

Pairs = AbstractSet[tuple[int, int]]


def crossing_quads(points: numpy.ndarray, quads: numpy.ndarray, since: int = 0) -> Pairs:
    # Pairs with the smaller number first. `since`: only those with a quad from this number on.
    # Quads that share a vertex do not count.
    count = len(quads)
    halves = numpy.concatenate((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]])).tolist()
    owners = [half for half in range(2 * count) if half % count >= since]
    if not owners:
        return set()
    places = points.tolist()
    whole = BVHTree.FromPolygons(places, halves, epsilon=0.0)
    asked = whole
    if since:
        asked = BVHTree.FromPolygons(places, [halves[half] for half in owners], epsilon=0.0)
    corners = [frozenset(half) for half in halves]
    return {
        _ordered(owners[one] % count, other % count)
        for one, other in asked.overlap(whole)
        if owners[one] % count != other % count and not corners[owners[one]] & corners[other]
    }


def knot_sizes(points: numpy.ndarray, quads: numpy.ndarray) -> numpy.ndarray:
    # Of how many quads the knot is that each one is in, 0 for one that goes through no other. Quads
    # that cross or touch are of the same knot.
    sizes, pairs = numpy.zeros(len(quads), dtype=numpy.int64), crossing_quads(points, quads)
    if not pairs:
        return sizes
    pairs = numpy.array(list(pairs))
    crossing = numpy.unique(pairs)
    own = quads[crossing]
    first = numpy.concatenate((own.ravel(), quads[pairs[:, 0], 0]))
    second = numpy.concatenate((numpy.roll(own, -1, axis=1).ravel(), quads[pairs[:, 1], 0]))
    knot = connected_labels(len(points), first, second)[own[:, 0]]
    sizes[crossing] = numpy.bincount(knot)[knot]
    return sizes


def _ordered(one: int, other: int) -> tuple[int, int]:
    return (one, other) if one < other else (other, one)
