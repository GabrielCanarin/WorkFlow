# Rings round a small busy place: the quads inside its line are taken out and laid again as rings
# that close round it, with a small square field in the middle. No row outside is cut or turned.
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy

from ...services.polylines import point_tree
from ..guides.form import Form
from ..native import THREADS
from ..quad_mesh import QuadMesh, edge_uses
from ..vectors import unit
from .busy_plans import BusyPlans, Plan
from .charts import SideView
from .ground import Ground, Relaid
from .measures import between_quarters, quarter_turn, shapes_of
from .squares import Loose, Pull, Squares, ways_of

# How far round the form its quads are looked at: as shares of the farthest place of its line and of
# its radius, in quads more, and all of it once more.
_FARTHEST, _RADII, _MORE, _AGAIN = 1.7, 2.4, 2, 1.3
# As a cosine: quads that face away from the way the form does are not seen from there. In quads:
# how long one may look.
_AWAY, _LONGEST = -0.1, 4
# The lines for the rings inside, each a quad smaller, a little more round a large form: how many,
# the size that is large, and how small one may get as a share of the first.
_INNER_LINES, _SMALLER, _LARGE, _LEAST = (1, 2, 3), 0.95, 22, 0.3
_LEAST_SMALLER, _MOST_SMALLER = 0.7, 1.15
# How firmly the inner rings are drawn to their lines, tried one after the other.
_DRAWN = (0, 0.6)
_OUTER_WEIGHT, _INNER_WEIGHT = 0.35, 0.3
# A line this large lies outside the form's own, so the first ring inside runs on it.
_OUTSIDE = 1.1
_MOST_PLANS, _FEWEST_RINGS = 32, 2
# How many rows round the opening give way, and in how many rounds.
_GIVE_WAY, _ROUNDS, _LAST_ROUNDS = 4, 70, 8
# In quads: how near the middle plane a point stays on it, and how far points across may differ.
_ON_MIDDLE, _TWIN = 0.02, 0.45
# As a cosine: a corner that faces farther away is folded. In degrees: the worst corner allowed.
_FOLDED, _WORST = 0.15, 75
# Beyond this share of its radius the rows round the form are looked at.
_ROUND = 0.9


@dataclass(frozen=True)
class _Tried:
    # Whether it has to go, how much there is to mind, and what it is.
    unsound: bool
    score: float
    laid: Relaid
    rings: int


def rings_round_busy(mesh: QuadMesh, form: Form, ground: Ground) -> Relaid | None:
    return _Busy(mesh, form, ground).laid()


class _Busy:
    def __init__(self, mesh: QuadMesh, form: Form, ground: Ground) -> None:
        self._mesh, self._form, self._ground = mesh, form, ground
        self._view = SideView(ground.walls, form, ground.quad)
        self._flat = self._view.flat(mesh.points)
        self._radius = form.around * ground.quad / 2 / numpy.pi
        edges, uses = edge_uses(mesh.quads)
        self._border = numpy.unique(edges[uses == 1])

    def laid(self) -> Relaid | None:
        near, ring = self._near(), self._view.flat(self._form.ring)
        plans = BusyPlans(self._mesh, self._form, self._ground, self._flat).best(near, ring)
        if not plans:
            return None
        middles = self._flat[self._mesh.quads[near]]
        outside = numpy.linalg.norm(middles.mean(axis=1), axis=1) > self._radius * _ROUND
        self._turn = quarter_turn(middles[outside])
        self._inner = self._inner_lines(ring)
        # Nearly the whole time is spent in the compiled evening.
        with ThreadPoolExecutor(THREADS) as pool:
            tried = [each for some in pool.map(self._tried, plans[:_MOST_PLANS]) for each in some]
        best = min(tried, key=lambda each: (each.unsound, each.score))
        # One row alone hardly shows, the irregular points round it do.
        return None if best.unsound or best.rings < _FEWEST_RINGS else best.laid

    def _near(self) -> numpy.ndarray:
        # The quads round the form that face the way it does.
        mesh, form, quad = self._mesh, self._form, self._ground.quad
        farthest = numpy.linalg.norm(form.ring - form.middle, axis=1).max()
        reach = max(farthest * _FARTHEST, _RADII * self._radius) / quad + _MORE
        near = numpy.linalg.norm(mesh.points - form.middle, axis=1) < reach * _AGAIN * quad
        corners = mesh.points[mesh.quads]
        facing = numpy.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])
        near[mesh.quads[unit(facing) @ form.facing <= _AWAY]] = False
        chosen = numpy.flatnonzero(near[mesh.quads].all(axis=1))
        flat = self._flat[mesh.quads[chosen]]
        wide = numpy.linalg.norm(flat - flat[:, :1], axis=2).max(axis=1)
        return chosen[wide < _LONGEST * quad]

    def _inner_lines(self, ring: numpy.ndarray) -> list[numpy.ndarray]:
        # The rings inside go round as the line does, each a little smaller.
        radius = numpy.linalg.norm(ring, axis=1)
        around = numpy.clip(self._form.around / _LARGE, _LEAST_SMALLER, _MOST_SMALLER)
        shares = [
            numpy.clip(1 - number * _SMALLER * self._ground.quad * around / radius, _LEAST, 1)
            for number in _INNER_LINES
        ]
        return [self._view.at(ring * share[:, None]) for share in shares]

    def _tried(self, plan: Plan) -> list[_Tried]:
        mesh, count = self._mesh, len(self._mesh.points)
        points = numpy.concatenate((mesh.points, self._view.at(plan.flat)))
        stays = numpy.delete(mesh.quads, plan.opening.quads, axis=0)
        quads = numpy.concatenate((stays, plan.field.quads))
        reached = numpy.zeros(len(points), dtype=bool)
        reached[count:], reached[plan.opening.loop] = True, True
        for _ in range(_GIVE_WAY):
            reached[quads[reached[quads].any(axis=1)]] = True
        moving = quads[reached[quads].any(axis=1)]
        loose = self._loose(points, reached, moving)
        squares = Squares(moving, loose, self._ground.quad)
        tried = []
        for drawn in _DRAWN if plan.rings > 1 else _DRAWN[:1]:
            pulls = list(self._pulls(plan, loose.free, drawn))
            evened = squares.evened(points, self._ground.calm, _ROUNDS, pulls)
            if self._form.in_middle:
                self._put_on_both_sides(evened, loose.free)
            evened = squares.evened(evened, self._ground.nearest, _LAST_ROUNDS)
            unsound, score = self._judged(plan, evened, moving, drawn)
            laid = Relaid(QuadMesh(evened, quads), plan.opening.quads)
            tried.append(_Tried(unsound, score, laid, plan.rings))
        return tried

    def _loose(self, points: numpy.ndarray, reached: numpy.ndarray, moving: numpy.ndarray) -> Loose:
        free, middle, mirror = reached.copy(), None, self._ground.mirror
        free[moving[~reached[moving].all(axis=1)]] = False
        free[self._border] = False
        if mirror is not None:
            quad, count = self._ground.quad, len(self._mesh.points)
            off = points[:, 0] - mirror
            if not self._form.in_middle:
                side = numpy.sign(self._form.middle[0] - mirror)
                free[off * side < -_ON_MIDDLE * quad] = False
            middle = numpy.zeros(len(points), dtype=bool)
            middle[:count] = numpy.abs(off[:count]) < _ON_MIDDLE * quad
        return Loose(free, middle, mirror)

    def _pulls(self, plan: Plan, free: numpy.ndarray, drawn: float) -> Iterator[Pull]:
        # The row that is to run on the line: the edge of the opening, or the ring inside it when
        # the opening is wider. The rings after it go to the lines inside.
        form, rows = self._form, plan.field.rings
        first = 0 if plan.opening.scale < _OUTSIDE or plan.rings < 2 else 1
        row, ways = rows[first], ways_of(form.ring)
        yield Pull(row[free[row]], form.ring, ways, _OUTER_WEIGHT, form.hold)
        if drawn:
            hold = drawn * numpy.ones(len(ways))
            for ring, line in zip(rows[first + 1 :], self._inner, strict=False):
                yield Pull(ring, line, ways, _INNER_WEIGHT, hold)

    def _put_on_both_sides(self, points: numpy.ndarray, free: numpy.ndarray) -> None:
        # Points that lie across from each other get the mean of both, in place.
        moving, mirror = numpy.flatnonzero(free), self._ground.mirror
        places = points[moving]
        tree = point_tree(places)
        found = [tree.find(place)[1:] for place in self._ground.mirrored(places).tolist()]
        other = numpy.array([number for number, _ in found])
        near = numpy.array([away for _, away in found]) < _TWIN * self._ground.quad
        paired = near & (other[other] == numpy.arange(len(moving)))
        across = self._ground.mirrored(places[other])
        places[paired] = 0.5 * (places + across)[paired]
        places[paired & (other == numpy.arange(len(moving))), 0] = mirror
        points[moving] = self._ground.nearest(places)[0]

    def _judged(
        self, plan: Plan, points: numpy.ndarray, moving: numpy.ndarray, drawn: float
    ) -> tuple[bool, float]:
        around, quad = self._form.around, self._ground.quad
        facing = self._ground.nearest(points[moving].mean(axis=1))[1]
        shapes = shapes_of(QuadMesh(points, moving), facing)
        slant, aspects, areas = shapes.slants.max(axis=1), shapes.aspects, shapes.areas
        inner, quads = numpy.unique(plan.field.quads[-plan.field.inner :], return_inverse=True)
        turn = quarter_turn(self._view.flat(points[inner])[quads.reshape(-1, 4)])
        folded = numpy.sum(shapes.upright < _FOLDED)
        size = numpy.median(areas[-len(plan.field.quads) :]) / quad**2
        opening = plan.opening
        score = (
            numpy.mean(slant) / 12
            + numpy.mean(numpy.clip(slant - 30, 0, 60)) / 6
            + numpy.mean(numpy.log(aspects)) * 1.5
            + opening.irregular * 0.25
            + 0.3 * opening.meeting
            - 1.3 * min(plan.rings, 2)
            - (drawn > 0) * 0.25
            + 20 * folded / len(moving)
            + 0.6 * numpy.std(numpy.log(areas))
            + (aspects.max() > 4) * 1.0
            + 1.5 * abs(numpy.log(opening.scale))
            + 0.5 * abs(numpy.log(len(opening.loop) / around))
            + 0.8 * abs(numpy.log(size))
            + 1.5 * between_quarters(turn - self._turn)
        )
        return bool(folded or slant.max() > _WORST), score
