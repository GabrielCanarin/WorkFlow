# The surface a limb is laid on again: its nearest place that faces the right way, how much of the
# world sees a place and how sharply the surface turns there.
import numpy
from mathutils.bvhtree import BVHTree

from ...services.surface_topology import quad_vertex_normals, unit
from ..quad_mesh import QuadMesh, edges_of
from ..shape import Shape

# As a cosine: a wall that turns more from a place is not the one the place is on. In quads: how far
# the right wall is looked for when the nearest one is not.
_SAME_SIDE, _REACH = 0.3, 1.5
# How many ways a place is looked at from, and how far above the surface the look starts, in quads.
_LOOKS, _ABOVE = 40, 0.3
_EVEN_ROUNDS, _EVEN = 12, 0.5
# A mirror image that lies closer to the surface than this many quads lies on it, looked at in so
# many places.
_ON_SURFACE, _SAMPLES = 0.3, 4000


class Skin:
    def __init__(self, shape: Shape) -> None:
        self._shape = shape
        points, triangles = shape.points, shape.triangles
        self.tree = BVHTree.FromPolygons(points.tolist(), triangles.tolist())
        corners = points[triangles]
        self.facing = unit(
            numpy.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        )

    def facing_at(self, places: numpy.ndarray) -> numpy.ndarray:
        return self.facing[[self.tree.find_nearest(place)[2] for place in places.tolist()]]

    def laid(self, places: numpy.ndarray, facing: numpy.ndarray) -> numpy.ndarray:
        # Each place on the nearest wall that faces its way; where there is none it stays.
        laid = places.copy()
        for index, (place, ahead) in enumerate(zip(places.tolist(), facing, strict=True)):
            found, _, triangle, _ = self.tree.find_nearest(place)
            if found is None or self.facing[triangle] @ ahead <= _SAME_SIDE:
                beside = [
                    hit
                    for hit in self.tree.find_nearest_range(place, _REACH * self._shape.quad)
                    if self.facing[hit[2]] @ ahead > _SAME_SIDE
                ]
                if not beside:
                    continue
                found = min(beside, key=lambda hit: hit[3])[0]
            laid[index] = found
        return laid

    def evened(self, mesh: QuadMesh, moving: numpy.ndarray) -> QuadMesh:
        # The moving points go halfway to the middle of their neighbours, along the surface.
        first, second = edges_of(mesh.quads).T
        ends, others = numpy.r_[first, second], numpy.r_[second, first]
        points, count = mesh.points.copy(), len(mesh.points)
        valence = numpy.bincount(ends, minlength=count)[moving][:, None]
        for _ in range(_EVEN_ROUNDS):
            facing = quad_vertex_normals(points, mesh.quads)[moving]
            around = [numpy.bincount(ends, points[others, axis], count) for axis in range(3)]
            around = numpy.stack(around, axis=1)[moving]
            moved = points[moving] + _EVEN * (around / valence - points[moving])
            points[moving] = self.laid(moved, facing)
        return QuadMesh(points, mesh.quads)

    def seen(self, places: numpy.ndarray, facing: numpy.ndarray, far: float) -> numpy.ndarray:
        # The share of the world above each place that nothing of the shape hides from it.
        looks = unit(numpy.random.default_rng(0).normal(size=(_LOOKS, 3)))
        above = _ABOVE * self._shape.quad
        shares = numpy.empty(len(places))
        for index, (place, ahead) in enumerate(zip(places, facing, strict=True)):
            ways = looks * numpy.sign(looks @ ahead)[:, None]
            weight = ways @ ahead
            start = (place + above * ahead).tolist()
            clear = [self.tree.ray_cast(start, way, far)[0] is None for way in ways.tolist()]
            shares[index] = (weight * clear).sum() / weight.sum()
        return shares

    def evenness(self) -> float:
        # The share of the shape whose mirror image lies on the shape.
        points = self._shape.points
        samples = self._shape.mirrored(points[:: max(1, len(points) // _SAMPLES)])
        away = numpy.array([self.tree.find_nearest(place)[3] for place in samples.tolist()])
        return float((away < _ON_SURFACE * self._shape.quad).mean())
