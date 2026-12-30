# Tells whether a shape is one of thin layers close to each other, like feathers, strands or rags,
# and how much of the room between them may be closed.
from dataclasses import dataclass

import numpy

from ..core.quads import quad_size
from .surface_topology import Walls

# In quads asked for: a layer this thin takes quads on both walls that are nearly one, and a gap
# this narrow is about to be closed.
_THIN, _NARROW = 0.7, 2.0
# The least share of the surface that is thin, and of the surface with a narrow gap in front of it.
_MOSTLY_THIN, _CROWDED = 1 / 3, 0.1
# With more of it thin than this no gap can be kept: the rows would crumple.
_TOO_THIN = 0.5
# In quads of the clean surface: the least and the most of half a gap that is closed. The most is
# what any other shape gets.
_LEAST_CLOSED, _MOST_CLOSED = 0.25, 0.45
_PLACES, _SEED = 5_000, 2
# In quads: how far off the wall a look starts, and how far it goes.
_OFF, _FARTHEST = 1e-3, 20.0
_NOTHING_THERE = 99.0


@dataclass(frozen=True)
class Layers:
    # The share of the surface that is thin, and of the surface with another wall close by.
    thin: float
    crowded: float
    # Half the width of the widest gap to close, in quads of the clean surface. None as for any
    # other shape.
    closed: float | None = None
    # How many quads would keep the layers apart, where those asked for cannot.
    needed: int | None = None


def layers_of(
    points: numpy.ndarray, triangles: numpy.ndarray, target_quads: int, dense_quads: int
) -> Layers:
    corners = points[triangles]
    normals = numpy.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    areas = numpy.linalg.norm(normals, axis=1) / 2
    quad = quad_size(float(areas.sum()), target_quads)
    chosen = numpy.random.default_rng(_SEED).choice(len(areas), _PLACES, p=areas / areas.sum())
    middles = corners[chosen].mean(axis=1)
    facing = normals[chosen] / (2 * areas[chosen, None] + 1e-30)
    walls = Walls(points, triangles)
    inward = _room(walls, middles, -facing, quad)
    outward = _room(walls, middles, facing, quad)
    thin, crowded = float((inward < _THIN).mean()), float((outward < _NARROW).mean())
    if thin <= _MOSTLY_THIN or crowded <= _CROWDED:
        return Layers(thin, crowded)
    if thin > _TOO_THIN:
        needed = round(target_quads * (_THIN / float(numpy.median(inward))) ** 2)
        return Layers(thin, crowded, needed=needed)
    # Half the room there is in the middle.
    half = 0.5 * numpy.median(outward[outward < _NARROW])
    closed = half * quad / quad_size(float(areas.sum()), dense_quads)
    return Layers(thin, crowded, float(numpy.clip(closed, _LEAST_CLOSED, _MOST_CLOSED)))


def _room(walls: Walls, places: numpy.ndarray, ways: numpy.ndarray, quad: float) -> numpy.ndarray:
    # In quads: how far the next wall is that way.
    starts = (places + _OFF * quad * ways).tolist()
    found = [
        walls.ray_cast(start, way, _FARTHEST * quad)[3]
        for start, way in zip(starts, ways.tolist(), strict=True)
    ]
    away = [_NOTHING_THERE * quad if distance is None else distance for distance in found]
    return numpy.array(away) / quad
