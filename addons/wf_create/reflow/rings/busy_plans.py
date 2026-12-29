# The ways to lay rings into a small busy place, by a price told on the flat: which quads are taken
# out, how many rings, how the field in the middle lies.
from collections.abc import Iterator
from dataclasses import dataclass

import numpy

from ...services.polylines import point_tree
from ...services.surface_topology import outline_of
from ..guides.form import Form
from ..quad_mesh import QuadMesh
from .fields import Field, corners_of, field_of
from .ground import Ground
from .openings import Openings
from .squares import flat_field

# The sizes of the line that are tried, as shares of it.
_SCALES = numpy.arange(0.6, 1.2, 0.05)
# The fewest edges round an opening, the most irregular points on it, counted by how far each is
# from four quads, and the most quads round one.
_FEWEST, _MOST_IRREGULAR, _MOST_AROUND = 10, 8, 5
_RINGS = (1, 2, 3)
# How far the field may be from square, the most shifts tried of one, how far its corners may lie
# from those of the opening, and how many more quads there may be than before.
_LONGEST, _SHIFTS, _FROM_CORNERS, _MOST_NEW = 2.2, 5, 3.5, 99
_SAME_SHIFTS = 6
# In quads: how near a point lies to the one across from it, and to the middle plane.
_ACROSS, _ACROSS_FIELD, _ON_MIDDLE = 0.35, 0.5, 0.1
# How many plans of one opening and count of rings are kept.
_ALIKE = 4
# What a plan costs: for each irregular point, for one that meets its twin, for each edge between a
# corner of the field and one of the opening, for an edge or a count of quads far from what the form
# asks for, for a single ring, for a line far from the form's own and for quads turned over.
_IRREGULAR, _MEETING, _APART, _WRONG_EDGE, _WRONG_COUNT = 0.5, 0.5, 0.3, 0.8, 1.5
_ONE_RING, _WRONG_SCALE, _TURNED_OVER = 1.0, 2.0, 4
# Added where the field would not be the same on both sides of the middle plane.
_UNEVEN = 9


@dataclass(frozen=True)
class Opening:
    quads: numpy.ndarray
    loop: list[int]
    # How many quads more or less than four there will be round its points, with one ring in it,
    # and how many of these points will meet their own twin on the middle plane.
    irregular: int
    meeting: int
    # Where on the loop the opening turns a corner.
    corners: numpy.ndarray
    scale: float


@dataclass(frozen=True)
class Plan:
    price: float
    opening: Opening
    field: Field
    # Flat places for the new points.
    flat: numpy.ndarray
    rings: int


class BusyPlans:
    def __init__(self, mesh: QuadMesh, form: Form, ground: Ground, flat: numpy.ndarray) -> None:
        # flat: where the points of the mesh lie, seen from outside.
        self._mesh, self._form, self._ground, self._flat = mesh, form, ground, flat
        self._valence = numpy.bincount(mesh.quads.ravel(), minlength=len(mesh.points))

    def best(self, near: numpy.ndarray, ring: numpy.ndarray) -> list[Plan]:
        # The likeliest first. near: the quads round the form; ring: its line on the flat.
        plans = [
            plan
            for opening in self._openings(near, ring)
            for rings in _RINGS
            if len(opening.loop) / 4 + 2 * rings <= self._most_across(opening.scale)
            for plan in self._fields(opening, rings)
        ]
        kept, many = [], {}
        for plan in sorted(plans, key=lambda plan: plan.price):
            key = (id(plan.opening), plan.rings)
            many[key] = many.get(key, 0) + 1
            if many[key] <= _ALIKE:
                kept.append(plan)
        return kept

    def _most_across(self, scale: float) -> float:
        wide = self._form.around / numpy.pi * min(scale, 1.0)
        return 1.6 * wide * max(scale, 1.0) + 1

    def _openings(self, near: numpy.ndarray, ring: numpy.ndarray) -> Iterator[Opening]:
        across = self._across(near) if self._form.in_middle else None
        openings, seen = Openings(self._mesh.quads, near, self._flat, across), set()
        for scale in _SCALES:
            for quads in openings.within(ring * numpy.full(len(ring), scale)[:, None]):
                key = quads.tobytes()
                if key in seen:
                    continue
                seen.add(key)
                loop = outline_of(self._mesh.quads[quads].tolist())
                if loop is None or len(loop) < _FEWEST or len(loop) % 2:
                    continue
                opening = self._opening(quads, loop, scale)
                if opening is not None:
                    yield opening

    def _across(self, near: numpy.ndarray) -> numpy.ndarray:
        # For each near quad the one that lies across from it, or -1.
        middles = self._mesh.points[self._mesh.quads[near]].mean(axis=1)
        places = point_tree(middles)
        found = [places.find(place)[1:] for place in self._ground.mirrored(middles).tolist()]
        reach = _ACROSS * self._ground.quad
        return numpy.array([number if away < reach else -1 for number, away in found])

    def _opening(self, quads: numpy.ndarray, loop: list[int], scale: float) -> Opening | None:
        inside = numpy.bincount(self._mesh.quads[quads].ravel(), minlength=len(self._valence))
        around = self._valence[loop] - inside[loop] + 2
        irregular = int(numpy.abs(around - 4).sum())
        if irregular > _MOST_IRREGULAR or (around > _MOST_AROUND).any():
            return None
        meeting = 0
        if self._ground.mirror is not None and not self._form.in_middle:
            away = numpy.abs(self._mesh.points[loop][:, 0] - self._ground.mirror)
            meeting = int(((around > 4) & (away < _ON_MIDDLE * self._ground.quad)).sum())
        return Opening(quads, loop, irregular, meeting, numpy.flatnonzero(around > 4), scale)

    def _fields(self, opening: Opening, rings: int) -> Iterator[Plan]:
        count, first = len(opening.loop), len(self._mesh.points)
        for across in range(max(2, count // 4 - 3), count // 4 + 4):
            along = count // 2 - across
            if along < 2 or max(across, along) > _LONGEST * min(across, along):
                continue
            for apart, shift in self._shifts(opening, across, along):
                field = field_of(opening.loop, rings, across, shift, first)
                if len(field.quads) - len(opening.quads) <= _MOST_NEW:
                    flat, quads = flat_field(field, self._flat)
                    price = self._price(opening, rings, apart, flat[quads])
                    new = flat[len(flat) - (field.quads.max() + 1 - first) :]
                    yield Plan(price, opening, field, new, rings)

    def _shifts(self, opening: Opening, across: int, along: int) -> list[tuple[float, int]]:
        # The field lies as the rows round the opening do: its corners towards the corners of the
        # opening. Gives how far apart they are, in edges, with each shift.
        count, loop = len(opening.loop), numpy.array(opening.loop)
        square = across == along
        corners = corners_of(across, along, numpy.arange(count // 2 if square else count))
        apart = numpy.zeros(len(corners))
        if len(opening.corners):
            between = corners[:, None] - opening.corners[None, :, None] + count / 2
            apart = numpy.abs(between % count - count / 2).min(axis=2).mean(axis=1)
        if self._form.in_middle:
            places = self._mesh.points[loop][corners]
            across_from = self._ground.mirrored(places)
            away = numpy.linalg.norm(across_from[:, :, None] - places[:, None], axis=3)
            uneven = away.min(axis=2).max(axis=1) > _ACROSS_FIELD * self._ground.quad
            apart = apart + _UNEVEN * uneven
        order = numpy.argsort(apart, kind="stable")[: _SAME_SHIFTS if square else _SHIFTS]
        return [(apart[at], at) for at in order.tolist() if apart[at] <= _FROM_CORNERS]

    def _price(self, opening: Opening, rings: int, apart: float, corners: numpy.ndarray) -> float:
        # corners: of each quad on the flat.
        around, scale = self._form.around, opening.scale
        sides = numpy.roll(corners, -1, axis=1) - corners
        lengths, after = numpy.linalg.norm(sides, axis=2), numpy.roll(sides, -1, axis=1)
        turns = sides[..., 0] * after[..., 1] - sides[..., 1] * after[..., 0]
        asked = around**2 / 4 / numpy.pi * scale**2
        return (
            opening.irregular * _IRREGULAR
            + _MEETING * opening.meeting
            + apart * _APART
            + _WRONG_EDGE * abs(numpy.log(len(opening.loop) / around))
            + _WRONG_COUNT * numpy.abs(numpy.log(len(corners) / asked))
            + (rings < 2) * _ONE_RING
            + _WRONG_SCALE * abs(numpy.log(scale))
            + _TURNED_OVER * numpy.mean(turns <= 0)
            + numpy.log(lengths.max(axis=1) / lengths.min(axis=1)).mean()
        )
