# The ways to lay rings round a soft swell, by a price told from its opening alone: an area with
# straight sides, one to three rings in it and a square field that lies as the rows round it do.
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy

from ..guides.form import Form
from .areas import Area
from .fields import corners_of
from .measures import between_quarters

_RINGS = (1, 2, 3)
# The fewest edges round an opening, the most irregular points on it, counted by how far each is
# from four quads, and the most quads round one.
_FEWEST, _MOST_IRREGULAR, _MOST_AROUND = 12, 5, 5
# In quads: how small the field may be. How far it may be from square, and how far its corners may
# lie from those of the opening, in edges.
_LEAST_FIELD, _LONGEST, _FROM_CORNERS = 3, 2.6, 1.6
# Half as much again for each edge more that the farthest corner of the opening lies from one of the
# field.
_FARTHEST = 0.5
# A corner of the opening may lie this much farther out than the line, as a logarithm.
_CORNER_OUT = 0.1
# So that a point in the very middle has a logarithm too.
_LEAST_AWAY = 1e-9
# How many plans are looked at closely, and how many of them with the same opening and rings.
MOST_PLANS, _ALIKE = 26, 2


@dataclass(frozen=True)
class SwellPlan:
    price: float
    area: Area
    rings: int
    # The size of the field, and where on the edge its first corner lies.
    across: int
    shift: int


@dataclass(frozen=True)
class SwellLine:
    # The line of a form on the flat: how far out it lies and how firmly it holds, at any angle.
    angles: numpy.ndarray
    radii: numpy.ndarray
    holds: numpy.ndarray

    @classmethod
    def of(cls, form: Form, flat: numpy.ndarray) -> "SwellLine":
        angles = numpy.arctan2(flat[:, 1], flat[:, 0])
        return cls(angles, numpy.linalg.norm(flat, axis=1), form.hold)

    def radius(self, angles: numpy.ndarray) -> numpy.ndarray:
        return numpy.interp(angles, self.angles, self.radii, period=2 * numpy.pi)

    def hold(self, angles: numpy.ndarray) -> numpy.ndarray:
        return numpy.interp(angles, self.angles, self.holds, period=2 * numpy.pi)


@dataclass(frozen=True)
class _Field:
    across: int
    along: int
    shift: int
    # What its place, its lie against the rows round the form and its stretch cost.
    price: tuple[float, float, float]


class SwellPlans:
    def __init__(self, form: Form, line: SwellLine, quad: float, lies: float) -> None:
        # lies: the angle on the flat of the rows round the form.
        self._form, self._line, self._quad, self._lies = form, line, quad, lies

    def best(
        self, areas: Sequence[Area], flat: numpy.ndarray, twins: Sequence[numpy.ndarray] | None
    ) -> list[SwellPlan]:
        # The likeliest first, not many of one opening, and some of every count of rings. flat:
        # where the points of the mesh lie. twins: for a form in the middle plane, for each area
        # which point of its loop lies across from each.
        plans = []
        for number, area in enumerate(areas):
            plans += self._plans(area, flat[area.loop], None if twins is None else twins[number])
        kept, many = [], {}
        for plan in sorted(plans, key=lambda plan: plan.price):
            alike, same_rings = (id(plan.area), plan.rings), plan.rings
            if many.get(alike, 0) >= _ALIKE or many.get(same_rings, 0) >= MOST_PLANS // 2:
                continue
            for key in (alike, same_rings):
                many[key] = many.get(key, 0) + 1
            kept.append(plan)
            if len(kept) >= MOST_PLANS:
                break
        return kept

    def _plans(
        self, area: Area, loop: numpy.ndarray, twins: numpy.ndarray | None
    ) -> Iterator[SwellPlan]:
        # loop: the edge of the area on the flat.
        count, around = len(area.loop), numpy.array(area.outside) + 2
        irregular = numpy.abs(around - 4).sum()
        if count % 2 or count < _FEWEST:
            return
        if irregular > _MOST_IRREGULAR or around.max() > _MOST_AROUND:
            return
        off = self._off_the_line(loop, around > 4)
        x, y = loop.T
        held = 0.5 * abs(numpy.sum(x * numpy.roll(y, -1) - y * numpy.roll(x, -1))) / self._quad**2
        fields = list(self._fields(loop, numpy.flatnonzero(around > 4), twins))
        for rings in _RINGS:
            for field in fields:
                apart, turned, stretched = field.price
                quads = count * rings + field.across * field.along
                price = (
                    6 * off**0.5
                    + 0.5 * apart
                    + 1.2 * turned
                    + 1.5 * max(0, numpy.log(quads / held))
                    + 0.4 * irregular
                    - 0.7 * min(rings, 2)
                    + 1.0 * stretched
                    + 1.0 * abs(numpy.log(count / self._form.around))
                )
                yield SwellPlan(price, area, rings, field.across, field.shift)

    def _off_the_line(self, loop: numpy.ndarray, corners: numpy.ndarray) -> float:
        # How far the edge of an area is from the line of the form, where that holds.
        angles = numpy.arctan2(loop[:, 1], loop[:, 0])
        away = numpy.maximum(numpy.linalg.norm(loop, axis=1), _LEAST_AWAY)
        out = numpy.log(away / self._line.radius(angles))
        hold = self._line.hold(angles)
        return ((out - _CORNER_OUT * corners) ** 2 * hold).sum() / hold.sum()

    def _fields(
        self, loop: numpy.ndarray, corners: numpy.ndarray, twins: numpy.ndarray | None
    ) -> Iterator[_Field]:
        # corners: where on the loop the area turns one.
        count = len(loop)
        for across in range(_LEAST_FIELD, count // 2 - 2):
            along = count // 2 - across
            if max(across, along) > _LONGEST * min(across, along):
                continue
            shifts = numpy.arange(count // 4 if across == along else count // 2)
            places = corners_of(across, along, shifts)
            apart = self._apart(places, corners, count)
            chosen = apart <= _FROM_CORNERS
            if twins is not None:
                chosen &= (numpy.sort(twins[places], axis=1) == numpy.sort(places, axis=1)).all(1)
            shifts, places, apart = shifts[chosen], loop[places[chosen]], apart[chosen]
            turned, stretched = self._lie(places, across, along)
            for shift, *price in zip(shifts.tolist(), apart, turned, stretched, strict=True):
                yield _Field(across, along, shift, tuple(price))

    def _apart(self, places: numpy.ndarray, corners: numpy.ndarray, count: int) -> numpy.ndarray:
        # How far the corners of the opening lie from those of the field, in edges.
        if not len(corners):
            return numpy.zeros(len(places))
        between = (corners[None, :, None] - places[:, None] + count / 2) % count - count / 2
        away = numpy.abs(between).min(axis=2)
        return away.mean(axis=1) + _FARTHEST * numpy.maximum(0, away.max(axis=1) - 1)

    def _lie(
        self, corners: numpy.ndarray, across: int, along: int
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        # How far each field is turned from the rows round the form, and how unlike its sides are.
        # corners: on the flat.
        first, second, third, fourth = corners.transpose(1, 0, 2)
        way = second + third - first - fourth
        turned = between_quarters(numpy.arctan2(way[:, 1], way[:, 0]) - self._lies)
        wide = _long(second - first) + _long(third - fourth)
        high = _long(third - second) + _long(fourth - first)
        wide, high = wide / 2 / self._quad, high / 2 / self._quad
        return turned, numpy.abs(numpy.log(across * high / (along * wide)))


def _long(ways: numpy.ndarray) -> numpy.ndarray:
    return numpy.sqrt(numpy.vecdot(ways, ways))
