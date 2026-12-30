# The evening of the quads round a small form: each one asks for the square-cornered shape nearest
# to it, some rows are drawn to lines, and all points stay on the surface.
import ctypes
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy

from ..native import LIBRARY, NearestPlaces, address, as_doubles, as_indices
from ..quad_mesh import edges_of
from ..vectors import unit
from .fields import Field

# How much the sides of a quad go to one length, from 0 to 1.
_EVENNESS = 0.25
_FLAT_ROUNDS = 200


@dataclass(frozen=True)
class Pull:
    # Points drawn to a closed line: how much, and how firmly at each place of the line, whose ways
    # they may still go along.
    points: numpy.ndarray
    line: numpy.ndarray
    ways: numpy.ndarray
    weight: float
    hold: numpy.ndarray


@dataclass(frozen=True)
class Loose:
    # Which points of a mesh may move, and which stay on the plane between both sides at this x.
    free: numpy.ndarray
    middle: numpy.ndarray | None
    mirror: float | None


def ways_of(line: numpy.ndarray) -> numpy.ndarray:
    # The way a closed line goes at each of its places.
    return unit(numpy.roll(line, -1, axis=0) - numpy.roll(line, 1, axis=0))


class Squares:
    def __init__(self, quads: numpy.ndarray, loose: Loose, quad: float) -> None:
        self._used, own = numpy.unique(quads, return_inverse=True)
        self._quads, self._quad = as_indices(own.reshape(-1, 4)), quad
        moving = numpy.flatnonzero(loose.free[self._used])
        self._moving, self._mirror = as_indices(moving), loose.mirror or 0
        self._number = numpy.full(len(loose.free), -1)
        self._number[self._used[moving]] = numpy.arange(len(moving))
        middle = loose.middle
        self._middle = None if middle is None else middle[self._used[moving]].astype(numpy.int8)

    def evened(
        self,
        points: numpy.ndarray,
        ground: NearestPlaces,
        rounds: int,
        pulls: Sequence[Pull] = (),
    ) -> numpy.ndarray:
        places = as_doubles(points[self._used])
        drawn = [self._number[pull.points] for pull in pulls]
        drawn = [numbers[numbers >= 0] for numbers in drawn]
        lines, ways, holds = (
            _joined([getattr(pull, name) for pull in pulls], as_doubles)
            for name in ("line", "ways", "hold")
        )
        pulled, weights = _joined(drawn, as_indices), as_doubles([pull.weight for pull in pulls])
        LIBRARY.rings_squared(
            ground.tree,
            len(places),
            address(places),
            len(self._quads),
            address(self._quads),
            len(self._moving),
            address(self._moving),
            rounds,
            ctypes.c_double(self._quad),
            ctypes.c_double(_EVENNESS),
            len(pulls),
            address(as_indices([len(numbers) for numbers in drawn])),
            address(pulled),
            address(as_indices([len(pull.line) for pull in pulls])),
            address(lines),
            address(ways),
            address(holds),
            address(weights),
            address(self._middle),
            ctypes.c_double(self._mirror),
        )
        evened = points.copy()
        evened[self._used] = places
        return evened


def _joined(parts: Sequence[numpy.ndarray], kind: Callable[..., numpy.ndarray]) -> numpy.ndarray:
    return kind(numpy.concatenate(parts) if parts else [])


def flat_field(field: Field, flat: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Flat places for the new points, each in the middle of the ones beside it, from where the
    # points of the mesh lie. Gives the places of all points of the field in rising order, and its
    # quads numbered that way.
    used, quads = numpy.unique(field.quads, return_inverse=True)
    quads = quads.reshape(-1, 4)
    old = int(numpy.searchsorted(used, len(flat)))
    places = numpy.empty((len(used), 2))
    places[:old] = flat[used[:old]]
    places[old:] = flat[field.rings[0]].mean(axis=0)
    edges = as_indices(edges_of(quads))
    LIBRARY.rings_middled(len(used), address(places), old, len(edges), address(edges), _FLAT_ROUNDS)
    return places, quads
