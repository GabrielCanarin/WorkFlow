# A small piece of a surface laid flat, no part of it over another (Tutte 1963, "How to draw a
# graph"): where on the surface each place of a rectangle is, however much the piece bends.
from dataclasses import dataclass
from typing import Self

import bpy
import numpy

from ...services.polylines import Line
from ...services.surface_gaps import border_loops
from ...services.surface_prep import reduced
from ...services.surface_topology import counted_edges
from .rail import Rail

# So many triangles are enough to find the places on.
_TRIANGLES = 1_500
# The least a side of a triangle counts, so that none is folded over another.
_LEAST, _FLAT = 0.05, 1e-20


@dataclass(frozen=True)
class Chart:
    points: numpy.ndarray
    triangles: numpy.ndarray
    # The vertices of its border, one after the other, and how much each of them counts for where
    # every vertex inside goes.
    rim: numpy.ndarray
    inside: numpy.ndarray
    share: numpy.ndarray

    @classmethod
    def of(cls, points: numpy.ndarray, triangles: numpy.ndarray) -> Self | None:
        # None where it is not one piece with one border.
        points, triangles = reduced(points, triangles, _TRIANGLES, bpy.data.scenes[0])
        used, triangles = numpy.unique(triangles, return_inverse=True)
        points, triangles = points[used], triangles.reshape(-1, 3)
        loops = border_loops(triangles)
        if len(loops) != 1 or not _is_disc(triangles):
            return None
        rim = numpy.array(loops[0])
        inside = numpy.setdiff1d(numpy.arange(len(points)), rim)
        pull = pull_of(points, triangles)
        pull = numpy.where(pull != 0, numpy.maximum(pull, _LEAST), 0)
        system = numpy.diag(pull.sum(axis=1)) - pull
        share = numpy.linalg.solve(system[numpy.ix_(inside, inside)], pull[numpy.ix_(inside, rim)])
        return cls(points, triangles, rim, inside, share)

    def places(
        self, border: numpy.ndarray, flat: numpy.ndarray, wanted: numpy.ndarray
    ) -> numpy.ndarray:
        # border, flat: places around the piece and where each of them is on a flat outline with no
        # dent. wanted: places inside of it.
        ring = self.points[numpy.append(self.rim, self.rim[0])]
        rail = Rail.of(Line(ring, True), float(numpy.linalg.norm(border[1] - border[0])))
        along = rail.nearest(border)
        steps = numpy.linalg.norm(numpy.diff(ring, axis=0), axis=1)
        rim = numpy.concatenate(([0.0], numpy.cumsum(steps)[:-1]))
        laid = numpy.empty((len(self.points), 2))
        for axis in range(2):
            laid[self.rim, axis] = numpy.interp(rim, along, flat[:, axis], period=rail.length)
        laid[self.inside] = self.share @ laid[self.rim]
        return self._found(laid, wanted)

    def _found(self, laid: numpy.ndarray, wanted: numpy.ndarray) -> numpy.ndarray:
        corners = laid[self.triangles]
        first, second = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
        area = _cross(first, second)
        area = numpy.where(numpy.abs(area) < _FLAT, _FLAT, area)
        away = wanted[:, None] - corners[:, 0]
        second_share, third_share = _cross(away, second) / area, _cross(first, away) / area
        shares = numpy.stack((1 - second_share - third_share, second_share, third_share), axis=2)
        # The one it is in, or as good as in.
        triangle = shares.min(axis=2).argmax(axis=1)
        share = numpy.clip(shares[numpy.arange(len(wanted)), triangle], 0, None)
        share /= share.sum(axis=1, keepdims=True)
        return (self.points[self.triangles[triangle]] * share[:, :, None]).sum(axis=1)


def _is_disc(triangles: numpy.ndarray) -> bool:
    edges = counted_edges(triangles)[0]
    return len(numpy.unique(triangles)) - len(edges) + len(triangles) == 1


def _cross(one: numpy.ndarray, other: numpy.ndarray) -> numpy.ndarray:
    return one[..., 0] * other[..., 1] - one[..., 1] * other[..., 0]


def pull_of(points: numpy.ndarray, triangles: numpy.ndarray) -> numpy.ndarray:
    # How much the two vertices of every side pull at each other: the cotangents across from it.
    pull = numpy.zeros((len(points), len(points)))
    for turn in range(3):
        start, end, across = numpy.roll(triangles, turn, axis=1).T
        one, other = points[start] - points[across], points[end] - points[across]
        twice = numpy.linalg.norm(numpy.cross(one, other), axis=1) + _FLAT
        cotangent = (one * other).sum(axis=1) / twice
        numpy.add.at(pull, (start, end), cotangent)
        numpy.add.at(pull, (end, start), cotangent)
    return pull
