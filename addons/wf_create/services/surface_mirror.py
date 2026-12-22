# Cuts a surface at its mirror planes, keeps the seam on them while the quads are laid, and joins
# the reflections into one mesh.
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

import numpy

from ..core.mirror import AXES, Plane

# Vertices this close to a plane are on it, on a mesh one unit large: a cut beside them would only
# leave slivers.
_ON_PLANE = 1e-4
# How far from the plane, in quads, the engine may leave the border of the part.
_SEAM_REACH = 0.3


def cut(
    points: numpy.ndarray, triangles: numpy.ndarray, planes: Sequence[Plane]
) -> tuple[numpy.ndarray, numpy.ndarray]:
    for plane in planes:
        points, triangles = _cut(points, triangles, plane)
        if not len(triangles):
            raise ValueError(f"The mesh has nothing on the side of {AXES[plane.axis]} to mirror.")
    return points, triangles


def _cut(
    points: numpy.ndarray, triangles: numpy.ndarray, plane: Plane
) -> tuple[numpy.ndarray, numpy.ndarray]:
    above = _above(points, plane)
    above[numpy.abs(above) < _ON_PLANE] = 0
    points = points.copy()
    points[above == 0, plane.axis] = plane.place

    side = numpy.sign(above)[triangles]
    inside = (side >= 0).all(axis=1) & (side > 0).any(axis=1)
    crossing = (side > 0).any(axis=1) & (side < 0).any(axis=1)
    # Each corner is followed by the place where the plane cuts the edge that leaves it, if it does.
    corners = triangles[crossing]
    following = numpy.roll(corners, -1, axis=1)
    cuts = above[corners] * above[following] < 0
    pairs = numpy.sort(numpy.stack((corners[cuts], following[cuts]), axis=1), axis=1)
    pairs, place = numpy.unique(pairs, axis=0, return_inverse=True)
    share = above[pairs[:, 0]] / (above[pairs[:, 0]] - above[pairs[:, 1]])
    added = points[pairs[:, 0]] + share[:, None] * (points[pairs[:, 1]] - points[pairs[:, 0]])
    added[:, plane.axis] = plane.place

    outline = numpy.full((len(corners), 6), -1)
    outline[:, ::2] = numpy.where(above[corners] >= 0, corners, -1)
    outline[:, 1::2][cuts] = len(points) + place.reshape(-1)
    # What is left of a triangle has three or four corners, in their order.
    order = numpy.argsort(outline < 0, axis=1, kind="stable")[:, :4]
    left = numpy.take_along_axis(outline, order, axis=1)
    four = left[:, 3] >= 0
    faces = numpy.concatenate((triangles[inside], left[:, :3], left[four][:, [0, 2, 3]]))
    used, renamed = numpy.unique(faces, return_inverse=True)
    return numpy.concatenate((points, added))[used], renamed.reshape(-1, 3)


def _above(points: numpy.ndarray, plane: Plane) -> numpy.ndarray:
    return plane.side * (points[:, plane.axis] - plane.place)


@dataclass(frozen=True)
class Seam:
    # The vertices of the part that belong to the plane, one column for each plane.
    planes: Sequence[Plane]
    on: numpy.ndarray

    @classmethod
    def of(cls, points: numpy.ndarray, quads: numpy.ndarray, planes: Sequence[Plane]) -> Self:
        ends = numpy.stack((quads, numpy.roll(quads, -1, axis=1)), axis=2).reshape(-1, 2)
        pairs, uses = numpy.unique(numpy.sort(ends, axis=1), axis=0, return_counts=True)
        length = numpy.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1)
        reach = _SEAM_REACH * float(numpy.median(length))
        border = pairs[uses == 1]
        on = numpy.zeros((len(points), len(planes)), dtype=bool)
        for column, plane in enumerate(planes):
            near = numpy.abs(_above(points, plane)) < reach
            on[border[near[border].all(axis=1)], column] = True
        return cls(planes, on)

    def hold(self, points: numpy.ndarray) -> numpy.ndarray:
        held = points.copy()
        for column, plane in enumerate(self.planes):
            beyond = self.on[:, column] | (_above(points, plane) < 0)
            held[beyond, plane.axis] = plane.place
        return held


def joined(
    points: numpy.ndarray, quads: numpy.ndarray, seam: Seam
) -> tuple[numpy.ndarray, numpy.ndarray]:
    on = seam.on
    for column, plane in enumerate(seam.planes):
        apart = ~on[:, column]
        reflected = points[apart]
        reflected[:, plane.axis] = 2 * plane.place - reflected[:, plane.axis]
        twin = numpy.arange(len(points))
        twin[apart] = len(points) + numpy.arange(len(reflected))
        points = numpy.concatenate((points, reflected))
        quads = numpy.concatenate((quads, twin[quads][:, ::-1]))
        on = numpy.concatenate((on, on[apart]))
    return points, quads


def section(points: numpy.ndarray, triangles: numpy.ndarray, plane: Plane) -> numpy.ndarray:
    # The line where the plane crosses the surface, as pairs of points.
    above = _above(points, plane)[triangles]
    corners, following = points[triangles], numpy.roll(points[triangles], -1, axis=1)
    after = numpy.roll(above, -1, axis=1)
    crossed = above * after < 0
    share = numpy.divide(above, above - after, out=numpy.zeros_like(above), where=crossed)
    places = corners + share[:, :, None] * (following - corners)
    met = crossed | (above == 0)
    pairs = met.sum(axis=1) == 2
    return places[pairs][met[pairs]].reshape(-1, 2, 3)
