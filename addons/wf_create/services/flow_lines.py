# The lines the user draws over a mesh for its quads to follow: where they join, meet and end.
from collections.abc import Sequence
from dataclasses import dataclass

import bpy
import numpy
from mathutils import Vector

from ..core.mirror import Plane
from .polylines import Line, reflected, resampled, smoothed
from .saved_lines import read_lines, store_lines

_CALM = 6


@dataclass(frozen=True)
class Reach:
    # How close is close, seen in the scene, which may stretch the mesh more one way than another.
    distance: float
    to_scene: numpy.ndarray

    def away(self, ways: numpy.ndarray) -> numpy.ndarray:
        return numpy.linalg.norm(ways @ self.to_scene.T, axis=-1)


def shown_lines(source: bpy.types.Object) -> list[tuple[int, Line]]:
    # With their number, the reflections too: they are the same line.
    lines = list(enumerate(read_lines(source)))
    for plane in _mirrors(source):
        lines += [
            (number, Line(reflected(line.points, plane), line.closed)) for number, line in lines
        ]
    return lines


def add_line(source: bpy.types.Object, line: Line, reach: Reach) -> None:
    # An end this close to a mirror reaches it, and one this close to another line continues it.
    line = line if line.closed else _to_the_mirrors(source, line, reach)
    others = read_lines(source)
    for number in range(len(others) - 1, -1, -1):
        together = _continued(others[number], line, reach)
        if together is not None:
            line = together
            del others[number]
    store_lines(source, [*others, line])


def remove_line(source: bpy.types.Object, number: int) -> None:
    lines = read_lines(source)
    del lines[number]
    store_lines(source, lines)


def clear_lines(source: bpy.types.Object) -> None:
    store_lines(source, [])


def line_near(lines: Sequence[tuple[int, Line]], place: Vector, reach: Reach) -> int | None:
    here = numpy.array(place)
    found = _nearest([_foot(line.points, here, reach) for _, line in lines], here, reach)
    return None if found is None else lines[found][0]


def landing(source: bpy.types.Object, place: Vector, reach: Reach) -> numpy.ndarray | None:
    # Where a line that starts or ends here meets one already drawn, or a mirror. The open end of a
    # line comes first, because the new one goes on from there.
    here = numpy.array(place)
    lines = [line for _, line in shown_lines(source)]
    ends = [line.points[end] for line in lines if not line.closed for end in (0, -1)]
    feet = [_foot(line.points, here, reach) for line in lines]
    for plane in _mirrors(source):
        foot = here.copy()
        foot[plane.axis] = plane.place
        feet.append(foot)
    for places in (ends, feet):
        found = _nearest(places, here, reach)
        if found is not None:
            return places[found]
    return None


def cut_at(points: numpy.ndarray, tip: numpy.ndarray, reach: Reach) -> numpy.ndarray:
    # The line up to where it last came close to the tip and then the tip, without what went past.
    away = reach.away(points - tip)
    beyond = numpy.flatnonzero(away > reach.distance)
    near = int(beyond[-1]) + 1 if len(beyond) else 0
    if near == len(points):
        return numpy.concatenate((points, tip[None]))
    closest = near + int(away[near:].argmin())
    return numpy.concatenate((points[: max(closest, 1)], tip[None]))


def _nearest(places: Sequence[numpy.ndarray], here: numpy.ndarray, reach: Reach) -> int | None:
    if not places:
        return None
    away = reach.away(numpy.array(places) - here)
    return int(away.argmin()) if away.min() <= reach.distance else None


def _foot(points: numpy.ndarray, place: numpy.ndarray, reach: Reach) -> numpy.ndarray:
    starts, ways = points[:-1], numpy.diff(points, axis=0)
    seen, there = ways @ reach.to_scene.T, (place - starts) @ reach.to_scene.T
    share = (there * seen).sum(axis=1) / numpy.maximum((seen**2).sum(axis=1), 1e-20)
    feet = starts + numpy.clip(share, 0, 1)[:, None] * ways
    return feet[int(reach.away(feet - place).argmin())]


def calmed(points: numpy.ndarray, closed: bool, spacing: float, seen: bpy.types.Object) -> Line:
    # What the hand drew without its shakes, back on the surface.
    line = Line(numpy.concatenate((points, points[:1])) if closed else points, closed)
    line = smoothed(resampled(line, spacing), _CALM)
    on_mesh = [seen.closest_point_on_mesh(place)[1][:] for place in line.points.tolist()]
    return Line(numpy.array(on_mesh), closed)


def _mirrors(source: bpy.types.Object) -> list[Plane]:
    settings = source.wf_create_retopology
    return [Plane(axis, settings.mirror_at[axis]) for axis in range(3) if settings.mirror[axis]]


def _to_the_mirrors(source: bpy.types.Object, line: Line, reach: Reach) -> Line:
    points = line.points
    for plane in _mirrors(source):
        for order in (slice(None), slice(None, None, -1)):
            tip = points[order][0].copy()
            tip[plane.axis] = plane.place
            if 0 < reach.away(tip - points[order][0]) <= reach.distance:
                points = numpy.concatenate((tip[None], points[order]))[order]
    return Line(points)


def _continued(first: Line, second: Line, reach: Reach) -> Line | None:
    if first.closed or second.closed:
        return None
    one, other = first.points, second.points
    # From each end of the first to each end of the second.
    away = reach.away(one[[0, -1], None] - other[None, [0, -1]])
    if away.min() > reach.distance:
        return None
    end, start = numpy.unravel_index(away.argmin(), away.shape)
    one, other = one if end else one[::-1], other[::-1] if start else other
    together = numpy.concatenate((one, other))
    # The other two ends meet as well: the ring is whole.
    closed = bool(away[1 - end, 1 - start] <= reach.distance)
    return Line(numpy.concatenate((together, together[:1])) if closed else together, closed)
