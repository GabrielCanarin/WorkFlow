# How much larger or smaller the quads are wanted where the user painted over the heat map.
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy

from ..core.heat import asked_growth
from ..runtime.heat import Strokes
from ..services.polylines import Spots, point_tree
from ..services.solid import Mesh
from ..services.step_files import loaded, paint_on
from ..services.surface_heat import HeatMap, facing_of, on_places, quad_sizes
from ..services.surface_topology import Surface


@dataclass(frozen=True)
class Sizes:
    # Of each place, as powers of e.
    places: Spots
    # What the engine was asked for, of which so much because it was painted.
    asked: numpy.ndarray
    change: numpy.ndarray
    # The size that was painted, whatever the map says there. Zero where nobody painted.
    painted: numpy.ndarray

    @classmethod
    def of(cls, mesh: Mesh, heat: Path, strokes: Strokes, detail: float, relief: float) -> Self:
        # heat: the map of the engine, on any copy of the mesh.
        points, facing = mesh[0], facing_of(Surface.of(*mesh))
        levels = on_places(HeatMap(**loaded(str(heat))), points, facing)
        plain = numpy.log(quad_sizes(levels, detail, relief))
        cover, hot = paint_on(strokes.named(), points, facing).T
        painted = asked_growth(detail) * (cover / 2 - hot)
        change = painted - cover * plain
        return cls(point_tree(points), plain + change, change, painted)

    def at(self, points: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
        nearest = self.places.nearest(points)[0]
        return self.asked[nearest], self.change[nearest], self.painted[nearest]
