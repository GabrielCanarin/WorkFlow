# The axis that most of a surface turns round: the line that the normals of the most triangles meet.
from dataclasses import dataclass
from typing import Self

import numpy

from ...services.surface_topology import face_normals
from ..vectors import soft_unit

# How many axes are tried, each fitted to so many normals, and on how many triangles it is judged.
_TRIES, _NORMALS, _JUDGED = 2500, 6, 2500
# How far a normal may pass beside the axis, as a share of the distance of its triangle: at first,
# and round after round while the axis is fitted to all that agree.
_LOOSE, _CLOSER = 0.12, (0.12, 0.08, 0.06, 0.06)
# In quads, and as a share of the size of the shape: nearer to the axis or farther away nothing
# counts.
_NEAREST, _FARTHEST = 1.5, 0.6
_FEWEST = 30


@dataclass(frozen=True)
class Facets:
    # Of every triangle: its middle, the way it faces and its area.
    middles: numpy.ndarray
    normals: numpy.ndarray
    areas: numpy.ndarray

    @classmethod
    def of(cls, points: numpy.ndarray, triangles: numpy.ndarray) -> Self:
        return cls(points[triangles].mean(axis=1), *face_normals(points, triangles))


@dataclass(frozen=True)
class Axis:
    way: numpy.ndarray
    place: numpy.ndarray
    # Two ways across it.
    first: numpy.ndarray
    second: numpy.ndarray

    @classmethod
    def along(cls, way: numpy.ndarray, place: numpy.ndarray) -> Self:
        side = [1.0, 0, 0] if abs(way[0]) < 0.7 else [0, 1.0, 0]
        first = soft_unit(numpy.cross(way, side))
        return cls(way, place, first, numpy.cross(way, first))

    def reckoned(self, points: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
        # How far each point lies along the two ways across the axis, and along it.
        over = points - self.place
        return over @ self.first, over @ self.second, over @ self.way


def axis_of(
    facets: Facets, chosen: numpy.ndarray, quad: float, size: float, dice: numpy.random.Generator
) -> Axis | None:
    # chosen: numbers of triangles, each as often as its area asks for. size: of the shape.
    search = _AxisSearch(facets.middles, facets.normals, _NEAREST * quad, _FARTHEST * size)
    share, line = 0.0, None
    for _ in range(_TRIES):
        tried = search.fitted(dice.choice(chosen, _NORMALS))
        if tried is None:
            continue
        agreeing = search.meets(*tried, chosen[:_JUDGED], _LOOSE).mean()
        if agreeing > share:
            share, line = agreeing, tried
    for loose in _CLOSER if line else ():
        agreeing = chosen[search.meets(*line, chosen, loose)]
        line = search.fitted_evenly(agreeing, size) if len(agreeing) >= _FEWEST else None
        if line is None:
            break
    if line is None:
        return None
    way, place = line
    way = way * numpy.sign(way[numpy.argmax(abs(way))])
    return Axis.along(way, place - ((place - facets.middles[chosen].mean(axis=0)) @ way) * way)


@dataclass(frozen=True)
class _AxisSearch:
    middles: numpy.ndarray
    normals: numpy.ndarray
    nearest: float
    farthest: float

    def fitted(self, chosen: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray] | None:
        # The way and a place of the line that these normals come nearest to.
        return _line_met(self.middles[chosen], self.normals[chosen])

    def fitted_evenly(
        self, chosen: numpy.ndarray, size: float
    ) -> tuple[numpy.ndarray, numpy.ndarray] | None:
        # Reckoned round their middle and by the size of the shape, or how far a normal turns would
        # weigh more or less than where it is.
        middle = self.middles[chosen].mean(axis=0)
        line = _line_met((self.middles[chosen] - middle) / size, self.normals[chosen])
        return line and (line[0], line[1] * size + middle)

    def meets(
        self, way: numpy.ndarray, place: numpy.ndarray, chosen: numpy.ndarray, loose: float
    ) -> numpy.ndarray:
        # Which of the normals run through the line.
        around = numpy.cross(way, self.middles[chosen] - place)
        away = numpy.linalg.norm(around, axis=1)
        beside = numpy.abs((around * self.normals[chosen]).sum(axis=1))
        return (beside < loose * away) & (away > self.nearest) & (away < self.farthest)


def _line_met(
    places: numpy.ndarray, normals: numpy.ndarray
) -> tuple[numpy.ndarray, numpy.ndarray] | None:
    lines = numpy.concatenate((numpy.cross(places, normals), normals), axis=1)
    met = numpy.linalg.eigh(lines.T @ lines)[1][:, 0]
    length = numpy.linalg.norm(met[:3])
    if length < 1e-6:
        return None
    return met[:3] / length, numpy.cross(met[:3], met[3:]) / length**2
