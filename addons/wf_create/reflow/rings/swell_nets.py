# One plan of rings round a soft swell, laid out and evened with all that lies round it.
from collections.abc import Sequence
from dataclasses import dataclass

import numpy

from ...services.polylines import point_tree
from ..guides.form import Form
from ..quad_mesh import QuadMesh, edges_of
from .charts import RayChart
from .fields import Field, field_of
from .ground import Ground, Relaid
from .squares import ways_of
from .surroundings import Evening, Movable, RingLine, Surroundings, Wanted
from .swell_plans import SwellLine, SwellPlan
from .swell_scores import Asked, Marks, beside_middle, irregular_price, marks_of, off_the_line

# How many rows round the new net are evened with it, and how much a point keeps to its place: at
# least, and so much more at the outermost ones. The first rows are as free as the net.
_WIDE, _FREE_ROWS, _STAY, _STAY_OUTSIDE = 7, 2, 0.02, 3.0
_NOT_REACHED = 99
# In quads: how near the middle plane a point stays on it, how far one may lie past it, and how far
# off the place across from it a point may lie.
_ON_MIDDLE, _PAST, _ACROSS = 0.05, 0.02, 0.5
# How much each quad keeps to the way of the rows round the form.
_KEPT_IN_FIELD, _KEPT_AROUND = 0.5, 0.12
# Where the net asks for smaller quads the others go some of the way, down to this share.
_LEAST_SIDE = 0.6
# How firmly a ring is drawn to the line, less this much of the hold.
_DRAWN, _LOOSE = 1.5, 0.05
# How many rounds on the calm surface, and then on the real one.
_ROUNDS, _LAST_ROUNDS = 30, 5
# The edge of the opening is drawn to the line, or else the first ring in it.
_DRAWN_ROWS = 2
# What is around the net counts more, and more again within so many quads of the middle plane.
_AROUND, _BESIDE_MIDDLE = 1.3, 3.2
# Two rings are better than one, which hardly shows, or three.
_RING_PRICES = {1: 0.8, 2: 0.0, 3: 0.3}


@dataclass(frozen=True)
class SwellPlace:
    # Where the plans are laid. flat: where the points of the mesh lie on the chart. way: how the
    # rows round the form run. still: the points on an open border.
    mesh: QuadMesh
    form: Form
    ground: Ground
    chart: RayChart
    line: SwellLine
    flat: numpy.ndarray
    way: numpy.ndarray
    still: Sequence[int]


@dataclass(frozen=True)
class SwellNet:
    marks: Marks
    laid: Relaid


def nets_of(place: SwellPlace, plan: SwellPlan) -> list[SwellNet]:
    return _Laying(place, plan).nets()


@dataclass(frozen=True)
class _Loose:
    # Which points may move and which quads are evened, which points stay on the plane between both
    # sides, and for a form in that plane the free points and the ones across from them.
    free: numpy.ndarray
    quads: numpy.ndarray
    middle: numpy.ndarray | None
    twins: tuple[numpy.ndarray, numpy.ndarray] | None


class _Laying:
    def __init__(self, place: SwellPlace, plan: SwellPlan) -> None:
        self._place, self._plan = place, plan
        self._form, self._ground = place.form, place.ground
        self._count, area = len(place.mesh.points), plan.area
        self._field = field_of(area.loop, plan.rings, plan.across, plan.shift, self._count)
        new = place.chart.at(_spread(place.flat, self._field, self._count))
        self._points = numpy.concatenate((place.mesh.points, new))
        self._replaced = numpy.array(sorted(area.quads))
        stay = numpy.delete(place.mesh.quads, self._replaced, axis=0)
        self._quads = numpy.concatenate((stay, self._field.quads))
        self._new = numpy.arange(len(self._quads)) >= len(stay)
        self._in_field = numpy.arange(len(self._quads)) >= len(self._quads) - self._field.inner
        self._two_sides = self._ground.mirror is not None and not self._form.in_middle

    def nets(self) -> list[SwellNet]:
        away = self._rows_away()
        loose = self._loose(away)
        if loose is None:
            return []
        outside = numpy.clip((away - _FREE_ROWS) / (_WIDE - _FREE_ROWS), 0, 1)
        stay = _STAY + _STAY_OUTSIDE * outside**3
        stay[self._count :] = 0
        moving, mirror = self._quads[loose.quads], self._ground.mirror
        surroundings = Surroundings(
            Movable(self._points, moving, loose.free, stay, loose.middle, mirror)
        )
        x, y = self._place.flat[self._plan.area.loop].T
        hold, line = self._place.line.hold(numpy.arctan2(y, x)), self._form.ring
        drawn, ways, nets = _DRAWN * numpy.clip(hold - _LOOSE, 0, 1), ways_of(line), []
        for row in self._field.rings[: min(self._plan.rings, _DRAWN_ROWS)]:
            evening = surroundings.evening(RingLine(row, drawn, line, ways))
            points = self._evened(evening, loose)
            missed = off_the_line(points[row], line, hold) / self._ground.quad
            laid = Relaid(QuadMesh(points, self._quads), self._replaced)
            nets.append(SwellNet(self._marks(points, loose, missed), laid))
        return nets

    def _rows_away(self) -> numpy.ndarray:
        # How many rows each point lies from the new net.
        away = numpy.full(len(self._points), _NOT_REACHED)
        away[self._count :], away[self._plan.area.loop] = 0, 0
        for row in range(_WIDE):
            reached = self._quads[(away[self._quads] <= row).any(axis=1)]
            away[reached] = numpy.minimum(away[reached], row + 1)
        return away

    def _loose(self, away: numpy.ndarray) -> _Loose | None:
        # None where the points of a form in the middle plane have none across from them.
        free, quad = away < _WIDE, self._ground.quad
        moving = free[self._quads].any(axis=1)
        free[self._place.still] = False
        middle, twins = None, None
        if self._two_sides:
            off = self._off_middle(self._points)
            middle = numpy.abs(off) < _ON_MIDDLE * quad
            middle[self._count :] = False
            free &= off >= -_PAST * quad
            moving &= self._off_middle(self._points[self._quads].mean(axis=1)) > 0
        elif self._form.in_middle:
            twins = self._twins(numpy.flatnonzero(free))
            if twins is None:
                return None
            own, across = twins
            middle = numpy.zeros(len(free), dtype=bool)
            middle[own[own == across]] = True
        return _Loose(free, moving & free[self._quads].any(axis=1), middle, twins)

    def _off_middle(self, places: numpy.ndarray) -> numpy.ndarray:
        # How far on the side of the form.
        mirror = self._ground.mirror
        return (places[:, 0] - mirror) * numpy.sign(self._form.middle[0] - mirror)

    def _twins(self, own: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray] | None:
        tree = point_tree(self._points[own])
        mirrored = self._ground.mirrored(self._points[own])
        found = [tree.find(place)[1:] for place in mirrored.tolist()]
        across = own[[number for number, _ in found]]
        if max(away for _, away in found) > _ACROSS * self._ground.quad:
            return None
        return (own, across) if len(numpy.unique(across)) == len(across) else None

    def _evened(self, evening: Evening, loose: _Loose) -> numpy.ndarray:
        kept = numpy.where(self._new, 0, _KEPT_AROUND)
        kept[self._in_field] = _KEPT_IN_FIELD
        lies = numpy.repeat(self._place.way[None], loose.quads.sum(), axis=0)
        wanted = Wanted(self._side_asked(), lies, kept[loose.quads])
        points = evening.evened(self._points, self._ground.calm, _ROUNDS, wanted)
        points = evening.evened(points, self._ground.nearest, _LAST_ROUNDS, wanted)
        if loose.twins is not None:
            own, across = loose.twins
            both = 0.5 * (points[own] + self._ground.mirrored(points[across]))
            points[own] = self._ground.nearest(both)[0]
            points[loose.middle, 0] = self._ground.mirror
        return points

    def _side_asked(self) -> float:
        # Between the length of a quad and that of the new ones.
        first, second, third, fourth = self._points[self._field.quads].transpose(1, 0, 2)
        areas = numpy.linalg.norm(numpy.cross(third - first, fourth - second), axis=1) / 2
        share = areas.mean() ** 0.5 / self._ground.quad
        return self._ground.quad * numpy.clip(share, _LEAST_SIDE, 1) ** 0.5

    def _marks(self, points: numpy.ndarray, loose: _Loose, missed: float) -> Marks:
        quad, quads = self._ground.quad, self._quads[loose.quads]
        around = numpy.bincount(self._quads.ravel(), minlength=len(points))
        irregular = numpy.unique(quads)
        irregular = irregular[(around[irregular] != 4) & loose.free[irregular]]
        price = irregular_price(points[irregular], around[irregular], quad)
        new = self._new[loose.quads]
        weights = numpy.where(new, 1, _AROUND)
        if self._two_sides:
            mirror = self._ground.mirror
            price += beside_middle(points[irregular], mirror, quad)
            off = numpy.abs(points[quads].mean(axis=1)[:, 0] - mirror)
            weights = weights * (1 + (off < _BESIDE_MIDDLE * quad))
        ringed = new & ~self._in_field[loose.quads]
        asked = Asked(quads, quad, self._place.way, weights, ringed)
        more = 0.22 * price + missed + _RING_PRICES[self._plan.rings]
        return marks_of(points, asked, self._ground.nearest, more)


def _spread(flat: numpy.ndarray, field: Field, count: int) -> numpy.ndarray:
    # Places on the flat for the new points: each in the middle of the ones beside it. count: how
    # many points there were before.
    edges = edges_of(field.quads)
    starts, ends = numpy.concatenate((edges, edges[:, ::-1])).T
    new = starts >= count
    starts, ends = starts[new] - count, ends[new]
    size = int(field.quads.max()) + 1 - count
    system, held = numpy.zeros((size, size)), numpy.zeros((size, 2))
    numpy.add.at(system, (starts, starts), 1)
    inside = ends >= count
    system[starts[inside], ends[inside] - count] = -1
    numpy.add.at(held, starts[~inside], flat[ends[~inside]])
    return numpy.linalg.solve(system, held)
