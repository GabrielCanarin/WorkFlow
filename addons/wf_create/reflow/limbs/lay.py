# The part of a sleeve between two closed rows laid again as a tube: one count of columns that run
# straight along the smooth field, and level rows, some of them on the lines of the shape that go
# round the limb.
import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy

from ...services.polylines import Line
from ...services.surface_topology import half_edges, halves
from ..quad_mesh import QuadMesh
from .chart import Chart, Measured, field_over, measured
from .closed_rows import ClosedRow
from .crossings import LinePlaces, lines_across
from .terrain import LevelLines

# A line that runs less along the limb than this runs round it.
_LEVEL = 0.4
# How a line that goes round is found: looked at in steps along the limb, in quads, and in sectors
# round it, of which this share must have a line within reach.
_STEP, _SECTORS, _REACH, _LEAST_COVER, _NEAR_BEST, _BEST_STEPS = 0.1, 24, 0.6, 0.35, 0.02, 6
# In quads: what belongs to such a line, how close to another or to an end none is taken any more,
# and what one takes off the search.
_BELONGS, _FROM_OTHERS, _FROM_ENDS, _TAKEN = 0.9, 1.1, 1, 1.3
# How the course of a line round the limb is followed: at so many turns, how far a place counts and
# how close the nearest one must be, as shares of a turn.
_COURSE, _COUNTS, _GAP, _COURSE_ROUNDS = 48, 0.02, 0.05, 2
# The rows are spread by the girth, read at so many places.
_READ, _LEAST_ROWS = 200, 3


@dataclass(frozen=True)
class CornerRow:
    # A line of the shape that goes round the limb: how far along, and by how much more or less at
    # even turns.
    along: float
    course: numpy.ndarray


@dataclass(frozen=True)
class LaidLimb:
    # New points come after those of the mesh in the numbers of the quads.
    points: numpy.ndarray
    quads: numpy.ndarray
    replaced: numpy.ndarray
    # How many rows lie between one corner row or end and the next, and the vertices on the corners.
    rows: list[int]
    corners: numpy.ndarray

    @property
    def corner_rows(self) -> int:
        return len(self.rows) - 1


class Laying:
    # The place for the tube: the quads between both rows, opened flat with the ends level.
    def __init__(self, near: ClosedRow, far: ClosedRow, quad: float) -> None:
        self._sleeve, self._quad = near.sleeve, quad
        self._near, self._far = near.turning, far.turning
        self._columns = len(self._near)
        self._between = self._sleeve.between(self._near, self._far)
        # The columns end evenly spaced on both rows, turned against each other as little as may be.
        even = numpy.arange(self._columns) / self._columns
        near_start, near_over = self._phase(self._near, even)
        far_start, far_over = self._phase(self._far, even)
        self._shift = round((far_start - near_start) * self._columns)
        far_start = near_start + self._shift / self._columns
        self._turns = near_start + even
        turns = numpy.r_[self._turns - near_over, far_start + even - far_over]
        self._chart, self._way = self._opened(turns)
        self._length = self._way.steps[-1]

    def _opened(self, turns: numpy.ndarray) -> tuple[Chart, Measured]:
        # turns: of the vertices of both rows.
        chart = self._sleeve.chart
        own, triangles = numpy.unique(
            halves(self._sleeve.quads[self._between]), return_inverse=True
        )
        triangles, points = triangles.reshape(-1, 3), chart.points[own]
        number = {vertex: at for at, vertex in enumerate(own.tolist())}
        jumps = {
            (number[start], number[end]): jump
            for (start, end), jump in chart.jumps.items()
            if start in number and end in number
        }
        ends = numpy.searchsorted(own, numpy.r_[self._near, self._far])
        turn = field_over(points, triangles, ends, turns, jumps)
        level = numpy.r_[numpy.zeros(self._columns), numpy.ones(self._columns)]
        field = field_over(points, triangles, ends, level)
        way = measured(LevelLines(points, triangles), field, self._quad)
        if way is None:
            raise ValueError("The quads between two closed rows are not one sleeve.")
        return Chart(points, triangles, way.along, turn, jumps), way

    def _phase(self, row: list[int], even: numpy.ndarray) -> tuple[float, numpy.ndarray]:
        # Where the first of evenly spaced columns meets a row, and how often each vertex of the row
        # lies past the cut.
        chart = self._sleeve.chart
        over = [chart.jumps.get(side, 0) for side in itertools.pairwise(row)]
        over = numpy.cumsum([0, *over])
        return (chart.turn[row] + over - even).mean(), over

    def corner_rows(self, lines: Sequence[Line]) -> list[CornerRow]:
        # The lines that go round nearly whole, each of which takes a row.
        places = lines_across(self._chart, lines, self._quad)
        places = places.chosen(places.steepness < _LEVEL)
        if not len(places.along):
            return []
        steps = numpy.arange(0, self._length, _STEP)
        cover = numpy.array([_covered(places, step) for step in steps])
        rows: list[CornerRow] = []
        while cover.max() > _LEAST_COVER:
            best = numpy.flatnonzero(cover >= cover.max() - _NEAR_BEST)[:_BEST_STEPS]
            # Another line that is as good may lie farther along: between both there is none.
            best = best[steps[best] - steps[best[0]] < _TAKEN]
            step = steps[int(numpy.median(best))]
            row = _corner_row(places.chosen(numpy.abs(places.along - step) < _BELONGS))
            if _FROM_ENDS < row.along < self._length - _FROM_ENDS and all(
                abs(row.along - other.along) > _FROM_OTHERS for other in rows
            ):
                rows.append(row)
            cover[numpy.abs(steps - step) < _TAKEN] = 0
        return sorted(rows, key=lambda row: row.along)

    def laid(
        self, mesh: QuadMesh, corners: Sequence[CornerRow], rows: Sequence[int] | None = None
    ) -> LaidLimb:
        # rows: the counts of the limb across from this one, taken where they fit.
        if rows is not None and len(rows) != len(corners) + 1:
            rows = None
        along, counts = self._rows_along(corners, rows)
        points = self._points(along, corners)
        count, vertices = len(along), self._sleeve.vertices
        numbers = numpy.empty((count, self._columns), dtype=numpy.int64)
        numbers[0] = vertices[self._near]
        numbers[1:-1] = len(mesh.points) + numpy.arange(len(points)).reshape(-1, self._columns)
        numbers[-1] = numpy.roll(vertices[self._far], self._shift)
        beside = numpy.roll(numbers, -1, axis=1)
        quads = numpy.stack((numbers[:-1], beside[:-1], beside[1:], numbers[1:]), axis=2)
        quads, replaced = quads.reshape(-1, 4), self._sleeve.chosen[self._between]
        if _same_way_round(mesh.quads, replaced, quads[0]):
            quads = quads[:, ::-1]
        on_corners = numbers[numpy.cumsum(counts)[:-1]].ravel()
        return LaidLimb(points, quads, replaced, counts, on_corners)

    def _rows_along(
        self, corners: Sequence[CornerRow], rows: Sequence[int] | None
    ) -> tuple[numpy.ndarray, list[int]]:
        # Where the rows lie: closer where the limb is thin, so that the quads stay square.
        length = self._length
        places = numpy.linspace(0, length, _READ)
        girths = numpy.interp(places, self._way.steps, self._way.girths)
        rising = numpy.cumsum(1 / numpy.sqrt(girths / self._columns)) * length / _READ
        rising -= rising[0]
        rising *= max(_LEAST_ROWS, len(self._between) / self._columns) / rising[-1]
        marks = [0, *(row.along for row in corners), length]
        along, counts = [0.0], []
        for number, (start, end) in enumerate(itertools.pairwise(marks)):
            first, last = numpy.interp([start, end], places, rising)
            count = max(1, round(last - first)) if rows is None else rows[number]
            counts.append(count)
            wanted = numpy.linspace(first, last, count + 1)[1:]
            along += [*numpy.interp(wanted, rising, places)]
            along[-1] = end
        return numpy.array(along), counts

    def _points(self, along: numpy.ndarray, corners: Sequence[CornerRow]) -> numpy.ndarray:
        # A row on a corner bends as the corner does, and those beside it a little less each.
        turns = numpy.arange(_COURSE + 1) / _COURSE
        level = numpy.zeros(self._columns)
        courses = [
            numpy.interp(self._turns % 1, turns, numpy.r_[row.course, row.course[:1]])
            for row in corners
        ]
        courses = numpy.array([level, *courses, level])
        marks = numpy.r_[0, [row.along for row in corners], self._length]
        bent = [
            place + numpy.array([numpy.interp(place, marks, course) for course in courses.T])
            for place in along
        ]
        turned = numpy.repeat(self._turns[None], len(along), axis=0)
        wanted = numpy.stack((numpy.array(bent), turned), axis=2)[1:-1]
        return self._chart.places_at(wanted.reshape(-1, 2))


def _covered(places: LinePlaces, step: float) -> float:
    near = places.turn[numpy.abs(places.along - step) < _REACH]
    return len(numpy.unique(((near % 1) * _SECTORS).astype(int))) / _SECTORS


def _corner_row(places: LinePlaces) -> CornerRow:
    middle = float(numpy.median(places.along))
    course = []
    for turn in numpy.arange(_COURSE) / _COURSE:
        away = numpy.abs((places.turn - turn + 0.5) % 1 - 0.5)
        weight = numpy.exp(-((away / _COUNTS) ** 2)) + 1e-6
        near = away.min() < _GAP
        course.append((weight @ places.along) / weight.sum() - middle if near else 0.0)
    course = numpy.array(course)
    for _ in range(_COURSE_ROUNDS):
        course = 0.25 * numpy.roll(course, 1) + 0.5 * course + 0.25 * numpy.roll(course, -1)
    return CornerRow(middle, course)


def _same_way_round(quads: numpy.ndarray, replaced: numpy.ndarray, first: numpy.ndarray) -> bool:
    # Whether a quad that stays has the first side of the new ones the same way round.
    stays = numpy.ones(len(quads), dtype=bool)
    stays[replaced] = False
    return bool((half_edges(quads[stays]) == first[:2]).all(axis=1).any())
