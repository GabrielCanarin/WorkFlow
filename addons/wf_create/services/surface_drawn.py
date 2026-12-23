# The lines the user drew over the mesh, as guides beside the creases that were found on it. Theirs
# come first: a crease that runs beside one gives way, and where both follow the same corner the
# drawn one moves onto it. Lengths are in quads.
from collections.abc import Sequence

import numpy

from ..core.mirror import Plane
from .polylines import Line, point_tree, resampled, samples, smoothed, tangents

# How far a drawn line goes to follow a corner, and how close two drawn lines may run.
_SNAP, _BESIDE = 1.0, 0.7
# The room a crease leaves beside a drawn line, as between two creases.
_CREASE_ROOM = 2.0
# Lines that run the same way, as the cosine between them. The others cross.
_SAME_WAY = 0.8
_STEP, _BLUR = 1 / 3, 3
_SHORTEST = 1.0
_SEAM_ROOM = 1.0


def drawn_on_part(lines: Sequence[Line], planes: Sequence[Plane]) -> list[Line]:
    # Every reflection, as the user sees them, cut at the planes.
    lines = list(lines)
    for plane in planes:
        lines += [Line(_across(line.points, plane), line.closed) for line in lines]
    for plane in planes:
        lines = [part for line in lines for part in _kept(line, plane)]
    return lines


def guides(
    drawn: Sequence[Line], creases: Sequence[Line], planes: Sequence[Plane], quad: float
) -> list[Line]:
    # `drawn` is already on the part that is made. The most important first.
    kept: list[Line] = []
    corners = samples(creases, _STEP * quad)
    for line in drawn:
        even = _snapped(resampled(line, _STEP * quad), corners, quad)
        kept += [
            part
            for free in _apart(even, samples(kept, _STEP * quad), _BESIDE * quad)
            for part in _off_the_planes(free, planes, quad)
            if part.length >= _SHORTEST * quad
        ]
    if not kept:
        return list(creases)
    taken = samples(kept, _STEP * quad)
    return kept + [
        part
        for crease in creases
        for part in _apart(crease, taken, _CREASE_ROOM * quad)
        if part.length >= _CREASE_ROOM * quad
    ]


def _snapped(line: Line, corners: tuple[numpy.ndarray, numpy.ndarray], quad: float) -> Line:
    beside, nearest = _beside(line, corners, _SNAP * quad)
    if not beside.any():
        return line
    points = numpy.where(beside[:, None], corners[0][nearest], line.points)
    if line.closed:
        points[-1] = points[0]
    return smoothed(Line(points, line.closed), _BLUR)


def _apart(line: Line, others: tuple[numpy.ndarray, numpy.ndarray], room: float) -> list[Line]:
    # What is left of the line where no other runs along with it.
    beside, _ = _beside(line, others, room)
    return _runs(line, ~beside)


def _beside(
    line: Line, others: tuple[numpy.ndarray, numpy.ndarray], room: float
) -> tuple[numpy.ndarray, numpy.ndarray]:
    places, along = others
    if not len(places):
        return numpy.zeros(len(line.points), dtype=bool), numpy.zeros(len(line.points), dtype=int)
    tree = point_tree(places)
    found = [tree.find(place) for place in line.points.tolist()]
    nearest = numpy.array([index for _, index, _ in found])
    close = numpy.array([distance for *_, distance in found]) < room
    same_way = numpy.abs((along[nearest] * tangents(line)).sum(axis=1)) > _SAME_WAY
    return close & same_way, nearest


def _off_the_planes(line: Line, planes: Sequence[Plane], quad: float) -> list[Line]:
    # The cut of a mirror is an edge already, so nothing runs along it.
    free, along = numpy.ones(len(line.points), dtype=bool), tangents(line)
    for plane in planes:
        near = numpy.abs(line.points[:, plane.axis] - plane.place) < _SEAM_ROOM * quad
        free &= ~(near & (numpy.abs(along[:, plane.axis]) < 1 - _SAME_WAY))
    return _runs(line, free)


def _runs(line: Line, chosen: numpy.ndarray) -> list[Line]:
    if chosen.all():
        return [line]
    points = line.points
    if line.closed:
        # Starting at a gap, no stretch is cut in two.
        start = int(numpy.argmin(chosen[:-1]))
        points, chosen = numpy.roll(points[:-1], -start, axis=0), numpy.roll(chosen[:-1], -start)
    changes = numpy.flatnonzero(numpy.diff(numpy.concatenate(([0], chosen.astype(int), [0]))))
    return [Line(points[start:end]) for start, end in changes.reshape(-1, 2) if end - start > 1]


def _kept(line: Line, plane: Plane) -> list[Line]:
    above = plane.side * (line.points[:, plane.axis] - plane.place)
    if (above >= 0).all():
        return [line]
    # The places where it crosses go in between, exactly on the plane.
    crossing = numpy.flatnonzero(above[:-1] * above[1:] < 0)
    share = (above[crossing] / (above[crossing] - above[crossing + 1]))[:, None]
    places = line.points[crossing] * (1 - share) + line.points[crossing + 1] * share
    places[:, plane.axis] = plane.place
    points = numpy.insert(line.points, crossing + 1, places, axis=0)
    above = numpy.insert(above, crossing + 1, 0.0)
    return _runs(Line(points, line.closed), above >= 0)


def _across(points: numpy.ndarray, plane: Plane) -> numpy.ndarray:
    points = points.copy()
    points[:, plane.axis] = 2 * plane.place - points[:, plane.axis]
    return points
