# A ribbon that stands on a surface along a line, and where it cuts the surface. The line may lie a
# little above or below it, as one does that was drawn on the other side of a mirror.
from dataclasses import dataclass
from typing import Self

import numpy

from .polylines import Line, Spots, point_tree, resampled, tangents
from .surface_split import Sides
from .surface_topology import (
    Surface,
    connected_labels,
    cross,
    triangle_tree,
    unit,
    vertex_sum,
)

# How many places of a whole line tell which side of it something is on, and how many more of them
# go on past each of its ends, because a line from edge to edge may end just short of them.
_PLACES, _PAST = 1536, 16
# A vertex is not left closer to the cut than this share of its edge, which would make a sliver.
_ROOM = 0.02
# A curve where the sides change is where the line cuts if it is the nearest one for this share of
# the line. The sides also change halfway between two stretches of it, far from both.
_OWN = 0.05


@dataclass(frozen=True)
class Ribbon:
    places: numpy.ndarray
    # At each place the way to the left of the line, over the surface.
    left: numpy.ndarray
    spots: Spots
    closed: bool

    @classmethod
    def on(cls, points: numpy.ndarray, triangles: numpy.ndarray, line: Line) -> Self:
        # line: with its places close together. triangles: the ones near it.
        surface = Surface.of(points, triangles)
        weighed = numpy.repeat(surface.normals * surface.areas[:, None], 3, axis=0)
        facing = vertex_sum(len(points), surface.triangles.ravel(), weighed)
        hit = triangle_tree(points, surface.triangles).nearest(line.points)[2]
        up = unit(unit(facing)[surface.triangles[hit]].sum(axis=1))
        return cls(
            line.points, unit(cross(up, tangents(line))), point_tree(line.points), line.closed
        )

    def crossed(self, points: numpy.ndarray, sides: Sides) -> tuple[numpy.ndarray, numpy.ndarray]:
        # Which sides of the triangles it goes through, and where.
        used, own = numpy.unique(sides.ends, return_inverse=True)
        nearest = self.spots.nearest(points[used])[0]
        away = ((points[used] - self.places[nearest]) * self.left[nearest]).sum(axis=1)
        first, second = away[own.reshape(-1, 2)].T
        crossed = (first < 0) != (second < 0)
        share = numpy.zeros(len(crossed))
        share[crossed] = first[crossed] / (first[crossed] - second[crossed])
        share = numpy.clip(share, _ROOM, 1 - _ROOM)[:, None]
        places = points[sides.ends[:, 0]] * (1 - share) + points[sides.ends[:, 1]] * share
        return self._own(crossed, places, sides), places

    def _own(self, crossed: numpy.ndarray, places: numpy.ndarray, sides: Sides) -> numpy.ndarray:
        # Only whole curves are left out: a part of one leads nowhere.
        if not crossed.any():
            return crossed
        curve = connected_labels(len(crossed), *passed(sides, crossed).T)
        closest = numpy.flatnonzero(crossed)[point_tree(places[crossed]).nearest(self.places)[0]]
        share = numpy.bincount(curve[closest], minlength=len(curve)) / len(self.places)
        own = crossed & (share > _OWN)[curve]
        if not self.closed:
            # It stops at its ends, and not where the surface does.
            nearest = self.spots.nearest(places[own])[0]
            own[own] = (nearest > 0) & (nearest < len(self.places) - 1)
        return own


def passed(sides: Sides, crossed: numpy.ndarray) -> numpy.ndarray:
    # Of each triangle that is cut in two, the two sides where that is done.
    through = crossed[sides.of]
    passing = through.sum(axis=1) == 2
    return sides.of[passing][through[passing]].reshape(-1, 2)


def closely(line: Line) -> Line:
    # With as many places as tell where the line goes.
    line = resampled(line, line.length / _PLACES)
    if line.closed:
        return line
    points, count = line.points, numpy.arange(1, _PAST + 1)[:, None]
    before = points[0] + count[::-1] * (points[0] - points[1])
    after = points[-1] + count * (points[-1] - points[-2])
    return Line(numpy.concatenate((before, points, after)))
