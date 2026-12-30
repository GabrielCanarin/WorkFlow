# How strongly a line leads the rows: what the surface turns across it, at the scale of a quad,
# beyond what it turns beside it.
import numpy

from ...services.polylines import Spots, point_tree
from ...services.surface_topology import cross, triangle_tree, vertex_sum
from ..vectors import degrees_between, dots, unit
from .stretches import ways_of

# In quads: over how much the way the surface faces is evened, and the two places on either side of
# the line where it is looked at.
_PATCH, _LOOKS = 0.5, (0.8, 1.5)
# What the surface turns beside the line counts so much.
_BESIDE = 0.8
# As a cosine: what faces more away than this is another wall.
_OTHER_WALL = -0.2


class Strength:
    def __init__(self, points: numpy.ndarray, triangles: numpy.ndarray, quad: float) -> None:
        self.quad, self.walls = quad, triangle_tree(points, triangles)
        self._points = point_tree(points)
        a, b, c = (points[triangles[:, corner]] for corner in range(3))
        across = numpy.tile(cross(b - a, c - a), (3, 1))
        # As long as the triangles round a point are large.
        self._normals = vertex_sum(len(points), triangles.T.ravel(), across)

    def along(self, line: numpy.ndarray, closed: bool) -> numpy.ndarray:
        # In degrees, at each point. A closed line does not repeat its first point.
        facing = self._facing(line, self.walls.nearest(line)[1].astype(float))
        aside = unit(cross(facing, ways_of(line, closed)))
        (left, far_left), (right, far_right) = (
            self._seen(line, facing, way) for way in (aside, -aside)
        )
        beside = (degrees_between(left, far_left) + degrees_between(right, far_right)) / 2
        return degrees_between(left, right) - _BESIDE * beside

    def _seen(
        self, place: numpy.ndarray, facing: numpy.ndarray, way: numpy.ndarray
    ) -> list[numpy.ndarray]:
        # The way the surface faces at each look, a walk over it from the line to one side.
        seen = []
        for reach in _LOOKS:
            place = self.walls.nearest(place + way * reach * self.quad)[0].astype(float)
            facing = self._facing(place, facing)
            way = unit(way - dots(way, facing)[:, None] * facing)
            seen.append(facing)
        return seen

    def _facing(self, places: numpy.ndarray, given: numpy.ndarray) -> numpy.ndarray:
        # Of the patch round each place, on the wall that faces the way given.
        place, point, _ = within(self._points, places, _PATCH * self.quad)
        normals = self._normals[point]
        same = dots(unit(normals), given[place]) > _OTHER_WALL
        place, normals = place[same], normals[same]
        if not len(place):
            return given
        found = numpy.bincount(place, minlength=len(places)) > 0
        facing = unit(vertex_sum(len(places), place, normals))
        return numpy.where(found[:, None], facing, given)


def within(
    points: Spots, places: numpy.ndarray, reach: float
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    # Every pair of a place and a point no farther than that from it, by their numbers, and how far.
    near = [points.find_range(place, reach) for place in places.tolist()]
    pairs = [(index, away) for found in near for _, index, away in found]
    point, away = numpy.array(pairs).reshape(-1, 2).T
    place = numpy.repeat(numpy.arange(len(places)), [len(found) for found in near])
    return place, point.astype(numpy.int64), away
