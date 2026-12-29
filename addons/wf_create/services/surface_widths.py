# How wide the quads may be across the lines their rows follow: thin right beside a line and wider
# with every row, so that a line gets rows of its own and the plain places between lines few.
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

import numpy

from ..core.mirror import Plane
from .polylines import Line, Spots, point_tree, reflected, samples

# In quads: how wide on the line, how much wider for each one away from it, and at the most.
_ON_LINE, _GROWTH, _WIDEST = 0.3, 0.2, 1.8
# In quads: how closely the lines are sampled.
_STEP = 0.25


@dataclass(frozen=True)
class Widths:
    # Points along the lines and the way each line runs there.
    _places: Spots
    _ways: numpy.ndarray

    @classmethod
    def beside(cls, lines: Sequence[Line], planes: Sequence[Plane]) -> Self | None:
        # `lines` and `planes` where a quad is one unit wide. None without lines: a round shape may
        # have none at all.
        lines = list(lines)
        for plane in planes:
            lines += [Line(reflected(line.points, plane), line.closed) for line in lines]
        if not lines:
            return None
        places, ways = samples(lines, _STEP)
        return cls(point_tree(places), ways)

    def at(self, points: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
        # How wide the quads may be at each point, and the way the nearest line runs.
        nearest, away = self._places.nearest(points)
        return numpy.clip(_ON_LINE + _GROWTH * away, _ON_LINE, _WIDEST), self._ways[nearest]
