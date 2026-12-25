# Finds where a mesh mirrors itself across each axis, and how much of it does. It reads evenly
# spread places instead of every triangle, so a million of them take a moment.
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy
from mathutils.kdtree import KDTree

from ..core.mirror import AXES
from .polylines import point_tree
from .surface_topology import face_normals

_PLACES, _PROBES, _FEW_PROBES = 20_000, 1_500, 500
# How far the surface may be from its reflection, on a mesh one unit large, and how far beside a
# place the nearest one may be, in distances between places.
_OFF, _BESIDE = 0.015, 3.0
_ROUNDS = 6
# A mesh flatter than this has no two sides.
_FLAT = 0.02
# The origin of the object is where its author meant the middle to be, unless it is clearly worse.
_ORIGIN_BONUS = 0.02
# In degrees: how the planes that stand upright are tried, from coarse to fine. The front of a model
# looks along an axis, so a slanted plane has to match clearly better.
_TURNS, _STRAIGHT_BONUS = (6.0, 1.5, 0.5), 0.04


@dataclass(frozen=True)
class Match:
    place: float
    share: float


@dataclass(frozen=True)
class TurnedMatch:
    # The plane across X once the mesh is turned so many degrees around Z.
    turn: float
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


def upright_match(points: numpy.ndarray, triangles: numpy.ndarray) -> TurnedMatch:
    # The best of all the planes that stand upright, of a mesh one unit large.
    places = _spread(points, triangles)
    coarse, *finer = _TURNS
    around = numpy.arange(-90, 90, coarse).tolist()
    for before, step in zip(_TURNS, finer, strict=False):
        best = _closest_turn(places, around)
        around = numpy.arange(best - before + step, best + before, step).tolist()
    slanted, _ = _turned_match(places, _closest_turn(places, around), _PROBES)
    straight = max(
        (_turned_match(places, turn, _PROBES)[0] for turn in (0.0, -90.0)),
        key=lambda match: match.share,
    )
    return slanted if slanted.share > straight.share + _STRAIGHT_BONUS else straight


def _closest_turn(places: _Places, turns: Sequence[float]) -> float:
    return max(turns, key=lambda turn: _turned_match(places, turn, _FEW_PROBES)[1])


def turned(points: numpy.ndarray, degrees: float) -> numpy.ndarray:
    # Around Z. By nothing they stay the same to the last digit.
    if not degrees:
        return points
    x, y, z = numpy.moveaxis(points, -1, 0)
    cosine, sine = _cosine_sine(degrees)
    return numpy.stack((cosine * x - sine * y, sine * x + cosine * y, z), axis=-1)


def _cosine_sine(degrees: float) -> tuple[float, float]:
    # A quarter turn leaves no crumbs: it only swaps the axes.
    if not degrees % 90:
        return ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))[int(degrees // 90) % 4]
    angle = math.radians(degrees)
    return math.cos(angle), math.sin(angle)


def _turned_match(places: _Places, degrees: float, probes: int) -> tuple[TurnedMatch, float]:
    # Turning the plane the other way is the same, and the places are only sorted once.
    # Beside the share that matches, the same counting less what is further off.
    cosine, sine = _cosine_sine(degrees)
    across = numpy.array((cosine, -sine, 0.0))
    along = places.points @ across
    low, high = float(along.min()), float(along.max())
    if high - low < _FLAT:
        return TurnedMatch(degrees, 0.0, 0.0), 0.0
    place = (low + high) / 2
    best, closest = TurnedMatch(degrees, place, 0.0), 0.0
    chosen = places.points[:probes]
    for _ in range(_ROUNDS + 1):
        shift = 2 * (place - along[:probes])[:, None] * across
        off, normals, close = _off_the_surface(places, chosen + shift)
        closeness = close * numpy.maximum(1 - numpy.abs(off) / _OFF, 0)
        if closeness.mean() > closest:
            closest = float(closeness.mean())
            best = TurnedMatch(degrees, place, float((closeness > 0).mean()))
        facing = normals[close] @ across
        if not (facing**2).sum():
            break
        place -= float((facing * off[close]).sum() / (2 * (facing**2).sum()))
    return best, closest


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
    return _off_the_surface(places, probes)


def _off_the_surface(
    places: _Places, probes: numpy.ndarray
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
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
