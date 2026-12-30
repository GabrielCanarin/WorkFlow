# Rings round a soft swell, planned together with all that lies round it. The opening has straight
# sides, so that rows and columns outside are met by whole rows, and then the whole surroundings,
# many rows wide, are evened as one.
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy

from ...services.polylines import point_tree
from ..guides.form import Form, frame
from ..limbs.faces import Faces
from ..native import THREADS
from ..quad_mesh import QuadMesh
from ..vectors import unit
from .areas import Area, Areas
from .charts import RayChart
from .ground import Ground, Relaid
from .swell_nets import SwellNet, SwellPlace, nets_of
from .swell_plans import SwellLine, SwellPlan, SwellPlans
from .swell_scores import Marks

# How far round the form its quads are looked at: as shares of the farthest place of its line and of
# its radius, in quads more, and how much farther than on the chart.
_FARTHEST, _RADII, _MORE, _AROUND = 1.6, 2.4, 2, 1.8
# In quads: how long one may look on the chart.
_LONGEST = 4
_NOWHERE = 1e9
# So that nothing is divided by zero.
_LEAST_RADIUS, _LEAST = 1e-9, 1e-30
# As shares of the way out to the line: where the area starts, how far out it may go, and where the
# rows round the form are looked at.
_START, _REACH, _ROUND = 0.5, 1.3, (0.85, 1.6)
_FEWEST_START = 2
# How many columns beside the plane between two alike sides keep their place, and in quads how near
# it a point stands on it and how near a quad lies to the one across from it.
_COLUMNS, _ON_MIDDLE, _ACROSS = 2, 0.05, 0.35
# In quads: how far the way of the rows is followed to see where it goes on the chart.
_STEP = 0.6
# So many nets of the likeliest plans come first, as the best of twelve was never more than .2 worse
# than the best of all. The rest is hopeless when all of these are above this score.
_FIRST_NETS, _HOPELESS = 12, 12
# Places that take rings well stay below 8 and crowded or edgy ones start at 9.8: there the rows
# that are there serve better.
_MOST_SCORE = 9
# In degrees the worst corner allowed, and the least width as a share of a quad.
_WORST, _LEAST_WIDTH = 70, 0.33


def rings_round_swell(mesh: QuadMesh, form: Form, ground: Ground) -> Relaid | None:
    return _Swell(mesh, form, ground).laid()


@dataclass(frozen=True)
class _Near:
    # Where the points lie on the chart, the quads that lie on it whole, and how far out the middle
    # of each quad is as a share of the way to the line.
    flat: numpy.ndarray
    quads: numpy.ndarray
    out: numpy.ndarray


class _Swell:
    def __init__(self, mesh: QuadMesh, form: Form, ground: Ground) -> None:
        self._mesh, self._form, self._ground = mesh, form, ground
        radius = form.around * ground.quad / 2 / numpy.pi
        farthest = numpy.linalg.norm(form.ring - form.middle, axis=1).max()
        self._reach = max(farthest * _FARTHEST, _RADII * radius) / ground.quad + _MORE
        self._chart = RayChart(ground.calm, form, ground.quad, self._reach)
        self._line = SwellLine.of(form, self._chart.flat(form.ring)[0])
        self._near = self._looked_at()

    def laid(self) -> Relaid | None:
        faces = Faces(self._mesh.quads)
        start, allowed = self._start(faces)
        if start is None:
            return None
        areas = Areas(faces, len(self._mesh.points), allowed)
        grown, way = areas.grown_from(start), self._way_of_rows()
        if self._form.in_middle:
            grown = self._same_on_both_sides(grown)
        plans = self._plans(grown, way)
        if not plans:
            return None
        place = SwellPlace(
            self._mesh,
            self._form,
            self._ground,
            self._chart,
            self._line,
            self._near.flat,
            way,
            sorted(areas.open_points),
        )
        best = min(_tried(place, plans), key=lambda net: net.marks.score, default=None)
        return best.laid if best is not None and _is_sound(best.marks) else None

    def _looked_at(self) -> _Near:
        points, quads, quad = self._mesh.points, self._mesh.quads, self._ground.quad
        away = numpy.linalg.norm(points - self._form.middle, axis=1)
        near = numpy.flatnonzero(away < _AROUND * self._reach * quad)
        flat, seen = numpy.full((len(points), 2), _NOWHERE), numpy.zeros(len(points), dtype=bool)
        flat[near], seen[near] = self._chart.flat(points[near])
        whole = numpy.flatnonzero(seen[quads].all(axis=1))
        corners = flat[quads[whole]]
        wide = numpy.linalg.norm(corners - corners[:, :1], axis=2).max(axis=1)
        whole = whole[wide < _LONGEST * quad]
        middles = numpy.full((len(quads), 2), _NOWHERE)
        middles[whole] = flat[quads[whole]].mean(axis=1)
        radius = self._line.radius(numpy.arctan2(middles[:, 1], middles[:, 0]))
        out = numpy.linalg.norm(middles, axis=1) / numpy.maximum(radius, _LEAST_RADIUS)
        return _Near(flat, whole, out)

    def _start(self, faces: Faces) -> tuple[list[int] | None, numpy.ndarray]:
        # The connected quads round the middle of the form, None where there are not enough, and
        # which quads an area may take.
        allowed = self._near.out < _REACH
        if self._ground.mirror is not None and not self._form.in_middle:
            allowed &= self._beside_middle()
        inner = numpy.flatnonzero((self._near.out < _START) & allowed)
        if len(inner) < _FEWEST_START:
            return None, allowed
        first = inner[numpy.argmin(self._near.out[inner])]
        parts = faces.connected(inner.tolist())
        return next(part for part in parts if first in part), allowed

    def _beside_middle(self) -> numpy.ndarray:
        # The quads on the side of the form but for the columns beside the plane between both.
        points, quads, mirror = self._mesh.points, self._mesh.quads, self._ground.mirror
        kept = numpy.abs(points[:, 0] - mirror) < _ON_MIDDLE * self._ground.quad
        columns = kept[quads].any(axis=1)
        for _ in range(_COLUMNS - 1):
            kept[quads[columns]] = True
            columns = kept[quads].any(axis=1)
        side = numpy.sign(self._form.middle[0] - mirror)
        return ~columns & ((points[quads].mean(axis=1)[:, 0] - mirror) * side > 0)

    def _way_of_rows(self) -> numpy.ndarray:
        # How the rows round the form run: a way within a quarter turn, square to how it faces.
        points, quads, near = self._mesh.points, self._mesh.quads, self._near.quads
        around = numpy.bincount(quads.ravel(), minlength=len(points))
        out = self._near.out[near]
        round_ = (out > _ROUND[0]) & (out < _ROUND[1]) & (around[quads[near]] == 4).all(axis=1)
        corners = points[quads[near[round_]]].transpose(1, 0, 2)
        sides = numpy.concatenate((corners[1] - corners[0], corners[2] - corners[1]))
        facing = unit(numpy.cross(corners[2] - corners[0], corners[3] - corners[1]))
        weights = numpy.concatenate([facing] * 2) @ self._form.facing
        first, second = frame(self._form.facing)
        turned = ((sides @ first) + 1j * (sides @ second)) ** 4
        ways = turned / numpy.maximum(numpy.abs(turned), _LEAST)
        whole = (ways * weights.clip(0) ** 2).sum()
        turn = numpy.angle(whole) / 4
        return numpy.cos(turn) * first + numpy.sin(turn) * second

    def _plans(self, areas: list[Area], way: numpy.ndarray) -> list[SwellPlan]:
        twins, quad = None, self._ground.quad
        if self._form.in_middle:
            twins = [self._twins(area) for area in areas]
        ahead = (self._form.middle + _STEP * quad * way)[None]
        x, y = unit(self._chart.flat(ahead)[0][0])
        plans = SwellPlans(self._form, self._line, quad, numpy.arctan2(y, x))
        return plans.best(areas, self._near.flat, twins)

    def _same_on_both_sides(self, areas: list[Area]) -> list[Area]:
        middles = self._mesh.points[self._mesh.quads].mean(axis=1)
        tree, across = point_tree(middles), []
        for middle in self._ground.mirrored(middles).tolist():
            _, quad, away = tree.find(middle)
            across.append(quad if away < _ACROSS * self._ground.quad else None)
        return [area for area in areas if all(across[quad] in area.quads for quad in area.quads)]

    def _twins(self, area: Area) -> numpy.ndarray:
        # Which point of the loop lies across from each.
        loop = self._mesh.points[area.loop]
        return numpy.linalg.norm(self._ground.mirrored(loop)[:, None] - loop[None], axis=2).argmin(
            axis=1
        )


def _tried(place: SwellPlace, plans: Sequence[SwellPlan]) -> list[SwellNet]:
    counts = numpy.cumsum([min(plan.rings, 2) for plan in plans])
    few = 1 + int(numpy.searchsorted(counts, _FIRST_NETS))
    # Most of the time is spent in compiled code.
    with ThreadPoolExecutor(THREADS) as pool:

        def nets(some: Sequence[SwellPlan]) -> list[SwellNet]:
            return [
                net for each in pool.map(lambda plan: nets_of(place, plan), some) for net in each
            ]

        first = nets(plans[:few])
        if first and min(net.marks.score for net in first) > _HOPELESS:
            return first
        return first + nets(plans[few:])


def _is_sound(marks: Marks) -> bool:
    return (
        not marks.folded
        and marks.worst <= _WORST
        and marks.least >= _LEAST_WIDTH
        and marks.score <= _MOST_SCORE
    )
