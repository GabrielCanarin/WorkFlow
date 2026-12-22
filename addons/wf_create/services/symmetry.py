# Finds where a mesh mirrors itself across each axis, and how much of it does. It reads evenly
# spread places instead of every triangle, so a million of them take a moment.
from collections.abc import Sequence
from dataclasses import dataclass

import numpy
from mathutils.kdtree import KDTree

from ..core.mirror import AXES
from .polylines import point_tree
from .surface_topology import face_normals

_PLACES, _PROBES = 20_000, 1_500
# How far the surface may be from its reflection, on a mesh one unit large, and how far beside a
# place the nearest one may be, in distances between places.
_OFF, _BESIDE = 0.015, 3.0
_ROUNDS = 6
# A mesh flatter than this has no two sides.
_FLAT = 0.02
# The origin of the object is where its author meant the middle to be, unless it is clearly worse.
_ORIGIN_BONUS = 0.02


@dataclass(frozen=True)
class Match:
    place: float
    share: float


@dataclass(frozen=True)
class _Places:
    points: numpy.ndarray
    normals: numpy.ndarray
    nearest: KDTree
    reach: float


def matches(
    points: numpy.ndarray, triangles: numpy.ndarray, origin: Sequence[float]
) -> tuple[Match, ...]:
    # One for each axis, of a mesh one unit large. `origin` is that of its object.
    places = _spread(points, triangles)
    low, high = points.min(axis=0), points.max(axis=0)
    return tuple(
        _match(places, axis, origin[axis], (low[axis], high[axis])) for axis in range(len(AXES))
    )


def _match(places: _Places, axis: int, origin: float, ends: tuple[float, float]) -> Match:
    low, high = ends
    middle = float(low + high) / 2
    if high - low < _FLAT:
        return Match(middle, 0.0)
    found = _settled(places, axis, middle)
    if low < origin < high:
        by_origin = Match(origin, _share(places, axis, origin))
        if by_origin.share + _ORIGIN_BONUS >= found.share:
            return by_origin
    return found


def _settled(places: _Places, axis: int, place: float) -> Match:
    # Moves the plane to where both sides lie on each other.
    best = Match(place, _share(places, axis, place))
    for _ in range(_ROUNDS):
        off, normals, close = _reflected(places, axis, place)
        across = normals[close, axis]
        if not (across**2).sum():
            break
        place -= float((across * off[close]).sum() / (2 * (across**2).sum()))
        share = _share(places, axis, place)
        if share > best.share:
            best = Match(place, share)
    return best


def _share(places: _Places, axis: int, place: float) -> float:
    off, _, close = _reflected(places, axis, place)
    return float((close & (numpy.abs(off) < _OFF)).mean())


def _reflected(
    places: _Places, axis: int, place: float
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    # How far each probe's reflection is off the surface, the way the surface faces there, and
    # whether there is any surface near it.
    probes = places.points[:_PROBES].copy()
    probes[:, axis] = 2 * place - probes[:, axis]
    hits = [places.nearest.find(probe) for probe in probes.tolist()]
    index = numpy.array([hit for _, hit, _ in hits])
    close = numpy.array([distance for *_, distance in hits]) < places.reach
    normals = places.normals[index]
    return ((probes - places.points[index]) * normals).sum(axis=1), normals, close


def _spread(points: numpy.ndarray, triangles: numpy.ndarray) -> _Places:
    normals, areas = face_normals(points, triangles)
    chance = numpy.random.default_rng(0)
    until = numpy.cumsum(areas)
    chosen = numpy.searchsorted(until, chance.random(_PLACES) * until[-1])
    chosen = numpy.minimum(chosen, len(triangles) - 1)
    shares = chance.dirichlet((1, 1, 1), _PLACES)
    spread = (points[triangles[chosen]] * shares[:, :, None]).sum(axis=1)
    reach = _BESIDE * float(numpy.sqrt(until[-1] / _PLACES))
    return _Places(spread, normals[chosen], point_tree(spread), reach)
