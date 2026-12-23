# The lines the user draws over a mesh for its quads to follow. They are saved on the original, in
# its own space, together with where a few of its vertices were: a new origin or an applied
# transform moves those, and the lines go along.
from collections.abc import Sequence

import bpy
import numpy
from mathutils import Matrix, Vector

from .polylines import Line, point_tree, resampled, smoothed

_ANCHORS = 8
# How far, on a mesh one unit large, the vertices may be from where one transform takes them all.
_MOVED_TOGETHER = 1e-4
_CALM = 6


def read_lines(source: bpy.types.Object) -> list[Line]:
    settings = source.wf_create_retopology
    if not settings.lines:
        return []
    moved = _movement(settings.line_anchors, source.data)
    return [
        Line(_places(line) @ moved[:3, :3].T + moved[:3, 3], line.closed) for line in settings.lines
    ]


def shown_lines(source: bpy.types.Object) -> list[tuple[int, Line]]:
    # With their number, the reflections too: they are the same line.
    settings = source.wf_create_retopology
    lines = list(enumerate(read_lines(source)))
    for axis in range(3):
        if settings.mirror[axis]:
            lines += [
                (number, Line(_reflected(line.points, axis, settings.mirror_at[axis]), line.closed))
                for number, line in lines
            ]
    return lines


def lines_in_engine(source: bpy.types.Object, to_local: Matrix) -> list[Line]:
    to_engine = numpy.array(to_local.inverted())
    return [
        Line(line.points @ to_engine[:3, :3].T + to_engine[:3, 3], line.closed)
        for line in read_lines(source)
    ]


def add_line(source: bpy.types.Object, line: Line, reach: float) -> None:
    # An end this close to a mirror reaches it, and one this close to another line continues it.
    line = line if line.closed else _to_the_mirrors(source, line, reach)
    others = read_lines(source)
    for number in range(len(others) - 1, -1, -1):
        together = _continued(others[number], line, reach)
        if together is not None:
            line = together
            del others[number]
    _store(source, [*others, line])


def remove_line(source: bpy.types.Object, number: int) -> None:
    lines = read_lines(source)
    del lines[number]
    _store(source, lines)


def clear_lines(source: bpy.types.Object) -> None:
    _store(source, [])


def line_near(source: bpy.types.Object, place: Vector, reach: float) -> int | None:
    lines = shown_lines(source)
    if not lines:
        return None
    numbers = numpy.repeat([number for number, _ in lines], [len(line.points) for _, line in lines])
    away = numpy.linalg.norm(
        numpy.concatenate([line.points for _, line in lines]) - numpy.array(place), axis=1
    )
    nearest = int(away.argmin())
    return int(numbers[nearest]) if away[nearest] <= reach else None


def landing(source: bpy.types.Object, place: Vector, reach: float) -> numpy.ndarray | None:
    # Where a line that starts or ends here meets one already drawn, or a mirror. The open end of a
    # line comes first, because the new one goes on from there.
    here = numpy.array(place)
    lines = [line for _, line in shown_lines(source)]
    ends = [line.points[end] for line in lines if not line.closed for end in (0, -1)]
    settings = source.wf_create_retopology
    feet = [_foot(line.points, here) for line in lines]
    for axis in range(3):
        if settings.mirror[axis]:
            foot = here.copy()
            foot[axis] = settings.mirror_at[axis]
            feet.append(foot)
    for found in (ends, feet):
        if found:
            away = numpy.linalg.norm(numpy.array(found) - here, axis=1)
            if away.min() <= reach:
                return found[int(away.argmin())]
    return None


def cut_at(points: numpy.ndarray, tip: numpy.ndarray, reach: float) -> numpy.ndarray:
    # The line up to where it last came close to the tip and then the tip, without what went past.
    away = numpy.linalg.norm(points - tip, axis=1)
    beyond = numpy.flatnonzero(away > reach)
    near = int(beyond[-1]) + 1 if len(beyond) else 0
    if near == len(points):
        return numpy.concatenate((points, tip[None]))
    closest = near + int(away[near:].argmin())
    return numpy.concatenate((points[: max(closest, 1)], tip[None]))


def _foot(points: numpy.ndarray, place: numpy.ndarray) -> numpy.ndarray:
    starts, ways = points[:-1], numpy.diff(points, axis=0)
    share = ((place - starts) * ways).sum(axis=1) / numpy.maximum((ways**2).sum(axis=1), 1e-20)
    feet = starts + numpy.clip(share, 0, 1)[:, None] * ways
    return feet[int(((feet - place) ** 2).sum(axis=1).argmin())]


def calmed(points: numpy.ndarray, closed: bool, spacing: float, seen: bpy.types.Object) -> Line:
    # What the hand drew without its shakes, back on the surface.
    line = Line(numpy.concatenate((points, points[:1])) if closed else points, closed)
    line = smoothed(resampled(line, spacing), _CALM)
    on_mesh = [seen.closest_point_on_mesh(place)[1][:] for place in line.points.tolist()]
    return Line(numpy.array(on_mesh), closed)


def _store(source: bpy.types.Object, lines: Sequence[Line]) -> None:
    settings = source.wf_create_retopology
    settings.lines.clear()
    for line in lines:
        saved = settings.lines.add()
        saved.closed = line.closed
        for _ in line.points:
            saved.places.add()
        saved.places.foreach_set("place", line.points.astype(numpy.float32).ravel())
    settings.line_anchors = _anchors(source.data).ravel()


def _places(line: bpy.types.PropertyGroup) -> numpy.ndarray:
    places = numpy.empty((len(line.places), 3), dtype=numpy.float32)
    line.places.foreach_get("place", places.ravel())
    return places.astype(numpy.float64)


def _anchors(mesh: bpy.types.Mesh) -> numpy.ndarray:
    count = len(mesh.vertices)
    return numpy.array([mesh.vertices[share * count // _ANCHORS].co for share in range(_ANCHORS)])


def _movement(saved: Sequence[float], mesh: bpy.types.Mesh) -> numpy.ndarray:
    # The transform that took all of them from where they were, or none: an edited mesh keeps its
    # lines where they are.
    before, after = numpy.array(saved).reshape(-1, 3), _anchors(mesh)
    whole = numpy.eye(4)
    if numpy.allclose(before, after, rtol=0, atol=_MOVED_TOGETHER * float(numpy.ptp(after))):
        return whole
    given = numpy.hstack((before, numpy.ones((_ANCHORS, 1))))
    found = numpy.linalg.lstsq(given, after, rcond=None)[0]
    if numpy.abs(given @ found - after).max() <= _MOVED_TOGETHER * float(numpy.ptp(after)):
        whole[:3] = found.T
    return whole


def _reflected(points: numpy.ndarray, axis: int, middle: float) -> numpy.ndarray:
    points = points.copy()
    points[:, axis] = 2 * middle - points[:, axis]
    return points


def _to_the_mirrors(source: bpy.types.Object, line: Line, reach: float) -> Line:
    settings, points = source.wf_create_retopology, line.points
    for axis in range(3):
        if not settings.mirror[axis]:
            continue
        middle = settings.mirror_at[axis]
        for end, order in ((0, slice(None)), (-1, slice(None, None, -1))):
            away = abs(points[end, axis] - middle)
            if 0 < away <= reach:
                tip = points[end].copy()
                tip[axis] = middle
                points = numpy.concatenate((tip[None], points[order]))[order]
    return Line(points)


def _continued(first: Line, second: Line, reach: float) -> Line | None:
    if first.closed or second.closed:
        return None
    one, other = first.points, second.points
    ends = point_tree(one[[0, -1]])
    start, finish = (ends.find(place) for place in other[[0, -1]].tolist())
    if min(start[2], finish[2]) > reach:
        return None
    if start[2] > finish[2]:
        other, start, finish = other[::-1], finish, start
    if start[1] == 0:
        one = one[::-1]
    together = numpy.concatenate((one, other))
    # Both ends meet: the ring is whole.
    closed = finish[2] <= reach and finish[1] != start[1]
    return Line(numpy.concatenate((together, together[:1])) if closed else together, closed)
