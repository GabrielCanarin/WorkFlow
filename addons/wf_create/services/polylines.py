# Lines over a surface as chains of points: measure, space evenly, smooth and look up.
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy
from mathutils.kdtree import KDTree

from ..core.mirror import Plane
from . import native


@dataclass(frozen=True)
class Line:
    # A closed line repeats its first point at the end.
    points: numpy.ndarray
    closed: bool = False

    @property
    def length(self) -> float:
        return float(length_of(self.points))


class Spots:
    # Points to look for the nearest of: Blender's own tree, made once it is asked for, and the same
    # search from many places at once.
    def __init__(self, points: numpy.ndarray) -> None:
        self._points = numpy.array(points)

    def __len__(self) -> int:
        return len(self._points)

    @cached_property
    def tree(self) -> KDTree:
        tree = KDTree(len(self._points))
        for index, point in enumerate(self._points.tolist()):
            tree.insert(point, index)
        tree.balance()
        return tree

    @cached_property
    def find(self) -> Callable[..., tuple]:
        return self.tree.find

    @cached_property
    def find_n(self) -> Callable[..., list[tuple]]:
        return self.tree.find_n

    @cached_property
    def find_range(self) -> Callable[..., list[tuple]]:
        return self.tree.find_range

    def nearest(self, places: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
        # For each place, which point is the nearest and how far it is.
        if native.LIBRARY and len(self._points):
            return self._search(places)
        found = [self.find(place) for place in places.tolist()]
        nearest = numpy.array([index for _, index, _ in found], dtype=numpy.int64)
        return nearest, numpy.array([distance for *_, distance in found])

    @cached_property
    def _search(self) -> native.PointSearch:
        return native.PointSearch(self._points)


def point_tree(points: numpy.ndarray) -> Spots:
    return Spots(points)


def reflected(points: numpy.ndarray, plane: Plane) -> numpy.ndarray:
    points = points.copy()
    points[..., plane.axis] = 2 * plane.place - points[..., plane.axis]
    return points


def above_mirror(points: numpy.ndarray, plane: Plane) -> numpy.ndarray:
    # How far each one is from a mirror, below zero on the side that is not made.
    return plane.side * (points[..., plane.axis] - plane.place)


def length_of(points: numpy.ndarray) -> float:
    return numpy.linalg.norm(numpy.diff(points, axis=0), axis=1).sum()


def lengths_along(points: numpy.ndarray) -> numpy.ndarray:
    # How far each point is from the first one, by the line.
    steps = numpy.linalg.norm(numpy.diff(points, axis=0), axis=1)
    return numpy.concatenate(([0.0], numpy.cumsum(steps)))


def placed(at: numpy.ndarray, lengths: numpy.ndarray, values: numpy.ndarray) -> numpy.ndarray:
    # The values, given by the row at these lengths along a line, at other places of it.
    return numpy.stack([numpy.interp(at, lengths, column) for column in values.T], axis=1)


def resampled(line: Line, spacing: float) -> Line:
    lengths = lengths_along(line.points)
    count = max(2, int(numpy.ceil(lengths[-1] / spacing)) + 1)
    wanted = numpy.linspace(0, lengths[-1], count)
    return Line(placed(wanted, lengths, line.points), line.closed)


def smoothed(line: Line, rounds: int) -> Line:
    points = line.points.copy()
    if line.closed:
        ring = points[:-1]
        for _ in range(rounds):
            ring = 0.5 * ring + 0.25 * (numpy.roll(ring, 1, axis=0) + numpy.roll(ring, -1, axis=0))
        return Line(numpy.concatenate((ring, ring[:1])), True)
    for _ in range(rounds):
        points[1:-1] = 0.5 * points[1:-1] + 0.25 * (points[:-2] + points[2:])
    return Line(points)


def tangents(line: Line) -> numpy.ndarray:
    points = line.points
    if line.closed:
        ring = points[:-1]
        ways = numpy.roll(ring, -1, axis=0) - numpy.roll(ring, 1, axis=0)
        ways = numpy.concatenate((ways, ways[:1]))
    else:
        ways = numpy.gradient(points, axis=0)
    return ways / (numpy.linalg.norm(ways, axis=1)[:, None] + 1e-20)


def samples(lines: Sequence[Line], spacing: float) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Every line at an even spacing: the points and the way each one runs.
    even = [resampled(line, spacing) for line in lines]
    if not even:
        return numpy.zeros((0, 3)), numpy.zeros((0, 3))
    return (
        numpy.concatenate([line.points for line in even]),
        numpy.concatenate([tangents(line) for line in even]),
    )


def farthest_apart(one: Line, other: Line) -> float:
    # How far the two are from each other where they are the farthest.
    there = point_tree(one.points).nearest(other.points)[1].max()
    return float(max(there, point_tree(other.points).nearest(one.points)[1].max()))


def walked(places: numpy.ndarray, links: numpy.ndarray) -> list[Line]:
    return [Line(places[chain], chain[0] == chain[-1]) for chain in chains(links)]


def chains(links: numpy.ndarray) -> list[list[int]]:
    # The places that the links lead through, one after the other, up to where they end or fork.
    around: dict[int, list[int]] = {}
    for one, other in links.tolist():
        around.setdefault(one, []).append(other)
        around.setdefault(other, []).append(one)
    used: set[tuple[int, int]] = set()
    found = []
    # Ends and forks first, so that only rings are left to start in the middle.
    for start in sorted(around, key=lambda place: len(around[place]) == 2):
        for following in around[start]:
            if (min(start, following), max(start, following)) in used:
                continue
            chain, before, here = [start], start, following
            while True:
                used.add((min(before, here), max(before, here)))
                chain.append(here)
                if len(around[here]) != 2 or here == start:
                    break
                one, other = around[here]
                before, here = here, other if one == before else one
                if (min(before, here), max(before, here)) in used:
                    break
            found.append(chain)
    return found
