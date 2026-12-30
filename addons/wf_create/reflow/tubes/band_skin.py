# The surface of a shape seen from a band: from an angle and a place of the profile to the point
# there.
import numpy
from mathutils import Vector

from ..vectors import soft_unit
from .profiles import Part, Profile

# The least cosine between the way asked for and that of the surface: straight ahead, and for the
# nearest place.
_FACING, _NEAR_FACING = 0.3, 0.1
# In quads, how far the nearest place that looks the right way may be.
_NEAR = 1.5
_BACK = 1e-6


class BandSkin:
    def __init__(self, part: Part, band: Profile) -> None:
        self._part, self._band = part, band
        self._ways = part.facets.normals

    def seen(
        self, turns: numpy.ndarray, places: numpy.ndarray
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        # The points on the band itself and the way it looks there.
        band, axis = self._band, self._band.axis
        places = numpy.clip(places, 0, len(band) - 1)
        first = numpy.minimum(places.astype(int), len(band) - 2)
        share = (places - first)[:, None]
        line, ways, middles = (
            values[first] * (1 - share) + values[first + 1] * share
            for values in (band.points, band.ways, band.middles)
        )
        ways = soft_unit(ways)
        out = numpy.cos(turns)[:, None] * axis.first + numpy.sin(turns)[:, None] * axis.second
        points = axis.place + line[:, :1] * out + line[:, 1:] * axis.way
        points = points + middles[:, :1] * axis.first + middles[:, 1:] * axis.second
        return points, ways[:, :1] * out + ways[:, 1:] * axis.way

    def met(self, points: numpy.ndarray, ways: numpy.ndarray, reach: float) -> numpy.ndarray:
        # Straight ahead or behind where the surface looks the same way, else the nearest place
        # that does, else the nearest one. reach: in quads.
        reach = reach * self._part.quad
        return numpy.array(
            [self._met(point, way, reach) for point, way in zip(points, ways, strict=True)]
        ).reshape(-1, 3)

    def _met(self, point: numpy.ndarray, way: numpy.ndarray, reach: float) -> Vector:
        walls, hits = self._part.walls, []
        for ahead in (way, -way):
            hit = walls.ray_cast(Vector(point - ahead * _BACK), Vector(ahead), reach)
            if hit[0] is not None and self._ways[hit[2]] @ way > _FACING:
                hits.append(hit)
        if not hits:
            near = walls.find_nearest_range(Vector(point), reach)
            hits = [hit for hit in near if self._ways[hit[2]] @ way > _FACING]
        if not hits:
            return walls.find_nearest(Vector(point))[0]
        return min(hits, key=lambda hit: hit[3])[0]

    def nearest(self, points: numpy.ndarray) -> numpy.ndarray:
        walls = self._part.walls
        return numpy.array([walls.find_nearest(Vector(point))[0] for point in points])

    def nearest_facing(self, points: numpy.ndarray, ways: numpy.ndarray) -> numpy.ndarray:
        return self._part.facing(points, ways, _NEAR * self._part.quad, _NEAR_FACING)[0]
