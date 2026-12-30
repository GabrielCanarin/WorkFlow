# Small places full of bends with calm surface all round them, like an eye or a knob. What is in one
# does not matter: rows close round it.
from collections.abc import Iterator
from dataclasses import dataclass

import numpy

from ...core.mirror import Plane
from ...services.polylines import point_tree, reflected
from ...services.surface_topology import connected_labels, face_normals, triangle_tree
from ..vectors import unit
from .evened import EvenedShapes, evened, rounds_over
from .form import Form, Kind, frame, laid

# In quads: a bend is read between the shape evened over the small size and over the large one, and
# spread over so much.
BEND_SIZES = _SMALL, _LARGE = 0.25, 1.0
_SPREAD = 0.5
# In degrees: past this a sharper bend counts no more, and the bends a busy place may start from.
_SHARPEST, _LEVELS = 60, (7, 8.5, 10, 12, 14.5, 17.5, 21, 25)
# In square quads, and the fewest points that have an outline.
_LEAST_AREA, _MOST_AREA, _FEWEST = 2, 60, 3
# How alike the surface of a place has to face.
_ONE_WAY = 0.7
# In quads: nearer to the plane between the sides than this a place is one in the middle.
_MIDDLE = 0.6
# In how many ways its outline is measured, and how many rounds close it and round it off.
_WAYS, _OUTLINE_ROUNDS = 48, 3
# In quads, from the outline: where the line round it runs, and where the surface has to be calm.
_LINE, _BESIDE = 0.3, (0.9, 1.5)
# In quads, how long the line may be; how long the place may be against its width, how full its
# outline and how round.
_SHORTEST, _LONGEST, _SLENDER, _FULL, _ROUND = 12, 26, 2.05, 0.55, 0.72
# How many times more a place bends than what is beside it, which counts as so many degrees or more,
# and on how much of the line it does: there the surface bends less than this share.
_CLEAR, _CALM, _ALL_ROUND, _LESS = 2.3, 2.0, 0.85, 0.75
# How firmly the rows hold to the line.
_HOLD = 0.4


@dataclass(frozen=True)
class _Seen:
    # A place as it is seen from outside, everything in quads: where its points lie from the middle,
    # and how far its outline is each way.
    middle: numpy.ndarray
    facing: numpy.ndarray
    in_middle: bool
    outline: numpy.ndarray
    slender: float
    full: float


def bends_of(shapes: EvenedShapes, mirror: float | None) -> numpy.ndarray:
    # In degrees, at every point: how much the shape turns from its own evened self.
    alike = (shapes.normals(_SMALL) * shapes.normals(_LARGE)).sum(axis=1)
    turned = numpy.minimum(numpy.degrees(numpy.arccos(numpy.clip(alike, -1, 1))), _SHARPEST) ** 2
    if mirror is not None:
        twin, away = point_tree(shapes.points).nearest(
            reflected(shapes.points, Plane(0, mirror, 1))
        )
        turned = numpy.where(away < shapes.quad, 0.5 * (turned + turned[twin]), turned)
    return evened(turned, shapes.pairs, rounds_over(_SPREAD * shapes.quad, shapes.edge)) ** 0.5


class BusyPlaces:
    def __init__(self, shapes: EvenedShapes, bends: numpy.ndarray, mirror: float | None) -> None:
        self._shapes, self._bends, self._mirror = shapes, bends, mirror
        self._walls = triangle_tree(shapes.points, shapes.triangles)
        self._places = point_tree(shapes.points)
        _, areas = face_normals(shapes.points, shapes.triangles)
        corners, count = shapes.triangles.ravel(), len(shapes.points)
        self._areas = numpy.bincount(corners, numpy.repeat(areas / 3, 3), count)

    def forms(self) -> list[Form]:
        # The same place may come more than once, seen from another level.
        found = (
            self._form(points, area) for level in _LEVELS for points, area in self._patches(level)
        )
        return [form for form in found if form is not None]

    def _patches(self, level: float) -> Iterator[tuple[numpy.ndarray, float]]:
        # The points of each patch that bends more than that, and its area in square quads.
        bent = self._bends > level
        inside = self._shapes.pairs[bent[self._shapes.pairs].all(axis=1)]
        chosen = numpy.flatnonzero(bent)
        labels = connected_labels(len(bent), *inside.T)[chosen]
        _, patch = numpy.unique(labels, return_inverse=True)
        areas = numpy.bincount(patch, self._areas[chosen]) / self._shapes.quad**2
        for name in numpy.flatnonzero((areas > _LEAST_AREA) & (areas < _MOST_AREA)).tolist():
            yield chosen[patch == name], areas[name]

    def _form(self, points: numpy.ndarray, area: float) -> Form | None:
        seen = self._seen(points, area)
        if seen is None or seen.slender > _SLENDER or seen.full <= _FULL:
            return None
        flat = _flat(seen.outline + _LINE)
        length = numpy.linalg.norm(flat - numpy.roll(flat, 1, axis=0), axis=1).sum()
        if 4 * numpy.pi * _area(seen.outline) / length**2 <= _ROUND:
            return None
        ring = self._laid(seen, _LINE)
        around = numpy.linalg.norm(ring - numpy.roll(ring, 1, axis=0), axis=1).sum()
        around /= self._shapes.quad
        clear = self._clear(points, seen) if _SHORTEST <= around <= _LONGEST else None
        if clear is None:
            return None
        worth = clear * seen.full * around**0.5
        hold = numpy.full(_WAYS, _HOLD)
        return Form(Kind.BUSY, seen.middle, seen.facing, ring, hold, around, worth, seen.in_middle)

    def _seen(self, points: numpy.ndarray, area: float) -> _Seen | None:
        if len(points) < _FEWEST:
            return None
        quad, weights = self._shapes.quad, self._areas[points]
        places, normals = self._shapes.points[points], self._shapes.normals(_LARGE)[points]
        middle = (places * weights[:, None]).sum(axis=0) / weights.sum()
        facing = (normals * weights[:, None]).sum(axis=0) / weights.sum()
        if numpy.linalg.norm(facing) < _ONE_WAY:
            return None
        facing, in_middle = unit(facing), False
        if self._mirror is not None:
            if middle[0] < self._mirror - _MIDDLE * quad:
                return None
            in_middle = abs(middle[0] - self._mirror) < _MIDDLE * quad
            if in_middle:
                middle[0], facing = self._mirror, unit(facing * [0, 1, 1])
        first, second = frame(facing)
        flat = numpy.stack(((places - middle) @ first, (places - middle) @ second), axis=1) / quad
        spread = numpy.linalg.eigvalsh(numpy.cov(flat.T, aweights=weights))
        outline = _outline(flat, in_middle)
        slender = (spread[1] / max(spread[0], 1e-9)) ** 0.5
        return _Seen(middle, facing, in_middle, outline, slender, area / _area(outline))

    def _laid(self, seen: _Seen, beyond: float) -> numpy.ndarray:
        flat = _flat(seen.outline + beyond) * self._shapes.quad
        return laid(self._walls, seen.middle, seen.facing, flat, self._shapes.quad)

    def _clear(self, points: numpy.ndarray, seen: _Seen) -> float | None:
        # How many times more the place bends than what lies round it.
        weights = self._areas[points]
        inside = (self._bends[points] * weights).sum() / weights.sum()
        around = numpy.concatenate([self._laid(seen, beyond) for beyond in _BESIDE])
        outside = self._bends[self._places.nearest(around)[0]]
        clear = inside / max(numpy.mean(outside), _CALM)
        all_round = numpy.mean(outside < _LESS * inside) > _ALL_ROUND
        return clear if clear > _CLEAR and all_round else None


def _outline(flat: numpy.ndarray, in_middle: bool) -> numpy.ndarray:
    # How far the points reach each way from the middle, with the gaps closed and rounded off.
    turns = numpy.arctan2(flat[:, 1], flat[:, 0])
    away = numpy.linalg.norm(flat, axis=1)
    apart = (turns - _turns()[:, None] + numpy.pi) % (2 * numpy.pi) - numpy.pi
    outline = numpy.where(numpy.abs(apart) < 2 * numpy.pi / _WAYS, away, 0).max(axis=1)
    for _ in range(_OUTLINE_ROUNDS):
        outline = numpy.maximum(outline, 0.5 * _both_beside(outline))
    for _ in range(_OUTLINE_ROUNDS):
        outline = 0.5 * outline + 0.25 * _both_beside(outline)
    if in_middle:
        outline = 0.5 * (outline + outline[(_WAYS // 2 - numpy.arange(_WAYS)) % _WAYS])
    return outline


def _both_beside(values: numpy.ndarray) -> numpy.ndarray:
    return numpy.roll(values, 1) + numpy.roll(values, -1)


def _turns() -> numpy.ndarray:
    return numpy.arange(_WAYS) * 2 * numpy.pi / _WAYS


def _flat(outline: numpy.ndarray) -> numpy.ndarray:
    return numpy.stack((numpy.cos(_turns()), numpy.sin(_turns())), axis=1) * outline[:, None]


def _area(outline: numpy.ndarray) -> float:
    beside = numpy.sum(outline * numpy.roll(outline, -1))
    return 0.5 * beside * numpy.sin(2 * numpy.pi / _WAYS)
