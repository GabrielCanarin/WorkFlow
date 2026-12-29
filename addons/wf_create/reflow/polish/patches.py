# The patches of a shape that its meshes are marked by: round places spread evenly over it, the same
# ones for every mesh. Both sides of a thin wall have their own.
import ctypes
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy

from ...services.polylines import Line, Spots, point_tree
from ...services.surface_topology import cross, unit
from ..native import LIBRARY, THREADS, address, as_doubles
from ..rows.guide_places import evenly
from ..shape import Shape

# In quads.
_RADIUS = 5.5
# In radii: how far apart the patches lie, and how much a place that looks another way is farther.
_APART, _TURNED = 0.75, 0.6
_PLACES = 24_000
# A patch is hidden when of so many ways out more than this share meet the shape again.
_WAYS, _LOOKED_AT, _BLOCKED = 400, 60, 0.8
_OFF_SURFACE = 0.002
# In quads: the step along a guide. A guide shorter than so many steps is not looked at.
_STEP, _SHORTEST = 0.36, 4
# A guide that turns more within four steps has a corner there.
_CORNER = numpy.cos(numpy.radians(40))
# In quads: a closed guide smaller than this is the edge of a small round piece.
_SMALL_ROUND = 8


@dataclass(frozen=True)
class Members:
    # Which rows lie in each patch, and the patch of each one of them.
    rows: numpy.ndarray
    patch: numpy.ndarray
    count: numpy.ndarray

    def total(self, values: numpy.ndarray) -> numpy.ndarray:
        return numpy.bincount(self.patch, values[self.rows], len(self.count))

    def mean(self, values: numpy.ndarray, more_than: int = 0) -> numpy.ndarray:
        # Zero where there are no more than so many.
        enough = self.count > more_than
        return numpy.where(enough, self.total(values) / numpy.maximum(self.count, 1), 0)

    def median(self, values: numpy.ndarray) -> numpy.ndarray:
        order = numpy.lexsort((values[self.rows], self.patch))
        begin = numpy.cumsum(self.count) - self.count
        ordered = numpy.append(values[self.rows][order], 0)
        low, high = begin + (self.count - 1) // 2, begin + self.count // 2
        return numpy.where(self.count > 0, (ordered[low] + ordered[high]) / 2, 0)


class GuidesSeen:
    def __init__(self, guides: Sequence[Line], quad: float) -> None:
        step = _STEP * quad
        spaced = [evenly(line, step) for line in guides if line.length >= _SHORTEST * step]
        nothing = numpy.zeros((0, 3))
        self.points = numpy.concatenate([nothing, *(guide.points for guide in spaced)])
        self.ways = numpy.concatenate([nothing, *(guide.ways for guide in spaced)])
        self.corners = numpy.concatenate(
            [nothing, *(guide.points[_turns(guide.ways)] for guide in spaced)]
        )
        self.small_rounds = [
            (middle, reach)
            for middle, reach in (_round(line) for line in guides if line.closed)
            if reach < _SMALL_ROUND * quad
        ]

    @cached_property
    def tree(self) -> Spots:
        return point_tree(self.points)


class Patches:
    def __init__(self, shape: Shape) -> None:
        self.radius = _RADIUS * shape.quad
        chance = numpy.random.default_rng(0)
        a, b, c = shape.points[shape.triangles].transpose(1, 0, 2)
        across = cross(b - a, c - a)
        areas = numpy.linalg.norm(across, axis=1)
        chosen = chance.choice(len(areas), _PLACES, p=areas / areas.sum())
        self.places = shape.points[shape.triangles[chosen]].mean(axis=1)
        self.normals = unit(across[chosen])
        self.rows = self.turned(self.places, self.normals)
        picked = self._spread_out()
        self.middles = self.rows[picked]
        self.hidden = _hidden(shape, self.places[picked], self.normals[picked], chance)

    def __len__(self) -> int:
        return len(self.middles)

    def turned(self, places: numpy.ndarray, normals: numpy.ndarray) -> numpy.ndarray:
        # Six numbers for each place: two that look different ways are farther from each other.
        return numpy.concatenate((places, normals * self.radius * _TURNED), axis=1)

    def members(self, rows: numpy.ndarray, part: float = 1) -> Members:
        # `part`: of the radius.
        wide = rows.shape[1]
        middles, rows = as_doubles(self.middles[:, :wide]), as_doubles(rows)
        begin = numpy.zeros(len(self) + 1, dtype=numpy.int64)
        members = None
        for _ in range(2):
            LIBRARY.places_within(
                len(self),
                address(middles),
                len(rows),
                address(rows),
                wide,
                ctypes.c_double(self.radius * part),
                address(begin),
                address(members),
                THREADS,
            )
            if members is None:
                members = numpy.empty(begin[-1], dtype=numpy.int32)
        count = numpy.diff(begin)
        return Members(members, numpy.repeat(numpy.arange(len(self)), count), count)

    def _spread_out(self) -> numpy.ndarray:
        rows, picked = as_doubles(self.rows), numpy.empty(len(self.rows), dtype=numpy.int32)
        foremost = int(self.rows[:, 1].argmin())
        apart = ctypes.c_double(_APART * self.radius)
        count = LIBRARY.places_spread_out(
            len(rows), rows.shape[1], address(rows), foremost, apart, address(picked)
        )
        return picked[:count]


def _hidden(
    shape: Shape, places: numpy.ndarray, normals: numpy.ndarray, chance: numpy.random.Generator
) -> numpy.ndarray:
    ways, places, normals = map(as_doubles, (unit(chance.normal(size=(_WAYS, 3))), places, normals))
    hidden = numpy.zeros(len(places), dtype=numpy.int8)
    LIBRARY.places_hidden(
        shape.nearest.tree,
        len(places),
        address(places),
        address(normals),
        ctypes.c_double(_OFF_SURFACE * shape.size),
        len(ways),
        address(ways),
        _LOOKED_AT,
        ctypes.c_double(_BLOCKED),
        address(hidden),
        THREADS,
    )
    return hidden > 0


def _turns(ways: numpy.ndarray) -> numpy.ndarray:
    at = numpy.arange(len(ways))
    before, after = numpy.maximum(at - 2, 0), numpy.minimum(at + 2, len(ways) - 1)
    return (ways[before] * ways[after]).sum(axis=1) < _CORNER


def _round(line: Line) -> tuple[numpy.ndarray, float]:
    middle = line.points.mean(axis=0)
    return middle, float(numpy.linalg.norm(line.points - middle, axis=1).max())
