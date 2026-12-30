# How much larger or smaller the quads are wanted where the user painted over the heat map.
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy

from ..runtime.heat import Strokes
from ..services.polylines import Spots, point_tree
from ..services.solid import Mesh
from ..services.step_files import loaded, paint_on
from ..services.surface_heat import HeatMap, facing_of, on_places, quad_sizes
from ..services.surface_topology import Surface

# The engine changes the sizes less than it is asked to. What is painted counts so many times what
# the map says, from the middle of the scale on, and the rows are pulled to this share of that.
_STRONGER, _PULLED = 2.0, 0.75


@dataclass(frozen=True)
class Sizes:
    # At each of these places, as a power of e. Zero where nobody painted.
    places: Spots
    growth: numpy.ndarray

    @classmethod
    def of(cls, mesh: Mesh, heat: Path, strokes: Strokes, detail: float, relief: float) -> Self:
        # heat: the map of the engine, on any copy of the mesh.
        points, facing = mesh[0], facing_of(Surface.of(*mesh))
        levels = on_places(HeatMap(**loaded(str(heat))), points, facing)
        cover, heat = paint_on(strokes.named(), points, facing).T
        paint = numpy.stack((cover, cover / 2 + _STRONGER * (heat - cover / 2)), axis=1)
        plain, painted = (quad_sizes(levels, detail, relief, each) for each in (None, paint))
        return cls(point_tree(points), _PULLED * numpy.log(painted / plain))

    def at(self, points: numpy.ndarray) -> numpy.ndarray:
        return self.growth[self.places.nearest(points)[0]]
