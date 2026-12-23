# Lines over a surface as chains of points: measure, space evenly, smooth and look up.
from collections.abc import Sequence
from dataclasses import dataclass

import numpy
from mathutils.kdtree import KDTree

from ..core.mirror import Plane


@dataclass(frozen=True)
class Line:
    # A closed line repeats its first point at the end.
    points: numpy.ndarray
    closed: bool = False

    @property
    def length(self) -> float:
        return float(numpy.linalg.norm(numpy.diff(self.points, axis=0), axis=1).sum())


def point_tree(points: numpy.ndarray) -> KDTree:
    tree = KDTree(len(points))
    for index, point in enumerate(points.tolist()):
        tree.insert(point, index)
    tree.balance()
    return tree


def reflected(points: numpy.ndarray, plane: Plane) -> numpy.ndarray:
    points = points.copy()
    points[..., plane.axis] = 2 * plane.place - points[..., plane.axis]
    return points


def resampled(line: Line, spacing: float) -> Line:
    steps = numpy.linalg.norm(numpy.diff(line.points, axis=0), axis=1)
    along = numpy.concatenate(([0.0], numpy.cumsum(steps)))
    count = max(2, int(numpy.ceil(along[-1] / spacing)) + 1)
    wanted = numpy.linspace(0, along[-1], count)
    points = [numpy.interp(wanted, along, line.points[:, axis]) for axis in range(3)]
    return Line(numpy.stack(points, axis=1), line.closed)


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
        along = numpy.roll(ring, -1, axis=0) - numpy.roll(ring, 1, axis=0)
        along = numpy.concatenate((along, along[:1]))
    else:
        along = numpy.gradient(points, axis=0)
    return along / (numpy.linalg.norm(along, axis=1)[:, None] + 1e-20)


def samples(lines: Sequence[Line], spacing: float) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Every line at an even spacing: the points and the way each one runs.
    even = [resampled(line, spacing) for line in lines]
    if not even:
        return numpy.zeros((0, 3)), numpy.zeros((0, 3))
    return (
        numpy.concatenate([line.points for line in even]),
        numpy.concatenate([tangents(line) for line in even]),
    )
