# Where two lines run close together the surface needs small triangles: between lines with no
# triangle inside, the engine finds no way across and leaves the strip out.
from collections.abc import Sequence

import numpy

from .polylines import Line, point_tree, samples
from .surface_split import split_edges
from .surface_topology import Surface

# In quads: how close two lines are to need them.
_NARROW = 1.5
_STEP = 0.25
# Lines side by side run the same way (the cosine), and what is between them is across. On the two
# faces of a thin sheet they are close but nothing lies between them.
_SAME_WAY, _ACROSS, _OTHER_FACE = 0.8, 0.5, -0.5
# How many triangles go from one line to the other and how fast they grow away from there.
_TRIANGLES_ACROSS, _GROWTH = 1.3, 1.0
# In quads.
_SMALLEST_EDGE, _BESIDE = 0.2, 4.0


class Narrows:
    def __init__(self, lines: Sequence[Line], quad: float, surface: Surface) -> None:
        self._quad = quad
        places, along = samples(lines, _STEP * quad)
        tree, around = point_tree(places), surface.tree()
        facing = numpy.array([around.find_nearest(place)[1][:] for place in places.tolist()])
        found, widths = [], []
        for index, place in enumerate(places.tolist()):
            near = [(other, away) for _, other, away in tree.find_range(place, _NARROW * quad)]
            others = numpy.array([other for other, _ in near])
            away = numpy.array([distance for _, distance in near])
            across = numpy.abs((places[others] - places[index]) @ along[index])
            beside = (away > 0) & (across < _ACROSS * away)
            beside &= numpy.abs(along[others] @ along[index]) > _SAME_WAY
            beside &= facing[others] @ facing[index] > _OTHER_FACE
            if beside.any():
                found.append(index)
                widths.append(away[beside].min())
        self._widths = numpy.array(widths)
        self._tree = point_tree(places[found]) if found else None

    def refined(self, surface: Surface, carried: numpy.ndarray) -> tuple[Surface, numpy.ndarray]:
        # The surface with more triangles there, and whatever its points carry for the new ones.
        if self._tree is None:
            return surface, carried

        def too_long(first: numpy.ndarray, second: numpy.ndarray) -> numpy.ndarray:
            middle = (first[:, :3] + second[:, :3]) / 2
            width, away = self._nearest(middle)
            beyond = numpy.maximum(away - width, 0)
            longest = width / _TRIANGLES_ACROSS + _GROWTH * beyond
            longest = numpy.maximum(longest, _SMALLEST_EDGE * self._quad)
            return numpy.linalg.norm(second[:, :3] - first[:, :3], axis=1) > longest

        both = numpy.concatenate((surface.points, carried), axis=1)
        points, triangles = split_edges(both, surface.triangles, too_long)
        return Surface.of(points[:, :3], triangles), points[:, 3:]

    def nearness(self, points: numpy.ndarray) -> numpy.ndarray:
        # 1 between two close lines, falling to 0 a few quads away.
        if self._tree is None:
            return numpy.zeros(len(points))
        _, away = self._nearest(points)
        return numpy.clip(1 - away / (_BESIDE * self._quad), 0, 1)

    def _nearest(self, points: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
        found = [self._tree.find(place)[1:] for place in points.tolist()]
        return (
            self._widths[[index for index, _ in found]],
            numpy.array([away for _, away in found]),
        )
