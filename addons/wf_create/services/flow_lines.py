# The lines the user draws over a mesh for its quads to follow. They are saved on the original, in
# its own space, together with where a few of its vertices were: a new origin or an applied
# transform moves those, and the lines go along.
from collections.abc import Sequence
from dataclasses import dataclass

import bpy
import numpy
from mathutils import Matrix, Vector

from ..core.mirror import Plane
from .mesh_data import vertex_positions
from .polylines import Line, reflected, resampled, smoothed

_ANCHORS = 8
# How far, on a mesh one unit large, the vertices may be from where one transform takes them all.
_MOVED_TOGETHER = 1e-4
_CALM = 6


@dataclass(frozen=True)
class Reach:
    # How close is close, seen in the scene, which may stretch the mesh more one way than another.
    distance: float
    to_scene: numpy.ndarray

    def away(self, ways: numpy.ndarray) -> numpy.ndarray:
        return numpy.linalg.norm(ways @ self.to_scene.T, axis=-1)


def read_lines(source: bpy.types.Object) -> list[Line]:
    settings = source.wf_create_retopology
    if not settings.lines:
        return []
    moved = _movement(settings, source.data)
    return [
        Line(_places(line) @ moved[:3, :3].T + moved[:3, 3], line.closed) for line in settings.lines
    ]


def shown_lines(source: bpy.types.Object) -> list[tuple[int, Line]]:
    # With their number, the reflections too: they are the same line.
    lines = list(enumerate(read_lines(source)))
    for plane in _mirrors(source):
        lines += [
            (number, Line(reflected(line.points, plane), line.closed)) for number, line in lines
        ]
    return lines


def lines_in_engine(source: bpy.types.Object, to_local: Matrix) -> list[Line]:
    to_engine = numpy.array(to_local.inverted())
    return [
        Line(line.points @ to_engine[:3, :3].T + to_engine[:3, 3], line.closed)
        for line in read_lines(source)
    ]


def add_line(source: bpy.types.Object, line: Line, reach: Reach) -> None:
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


def line_near(source: bpy.types.Object, place: Vector, reach: Reach) -> int | None:
    lines, here = shown_lines(source), numpy.array(place)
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


def _store(source: bpy.types.Object, lines: Sequence[Line]) -> None:
    settings = source.wf_create_retopology
    settings.lines.clear()
    for line in lines:
        saved = settings.lines.add()
        saved.closed = line.closed
        for _ in line.points:
            saved.places.add()
        saved.places.foreach_set("place", line.points.astype(numpy.float32).ravel())
    if lines and source.data.vertices:
        points = vertex_positions(source.data).astype(numpy.float64)
        settings.anchors = anchors = _apart(points)
        settings.anchors_at = points[anchors].ravel()


def _places(line: bpy.types.PropertyGroup) -> numpy.ndarray:
    places = numpy.empty((len(line.places), 3), dtype=numpy.float32)
    line.places.foreach_get("place", places.ravel())
    return places.astype(numpy.float64)


def _apart(points: numpy.ndarray) -> list[int]:
    # Four that span the mesh, or all of it that there is when it is flat, and four in between that
    # tell a transform from an edit.
    away = points - points.mean(axis=0)
    chosen = []
    for _ in range(4):
        farthest = int((away**2).sum(axis=1).argmax())
        chosen.append(farthest)
        if len(chosen) == 1:
            away = points - points[farthest]
            continue
        way = away[farthest] / (numpy.linalg.norm(away[farthest]) or 1.0)
        away = away - (away @ way)[:, None] * way
    between = _ANCHORS - len(chosen)
    return chosen + [share * len(points) // between for share in range(between)]


def _movement(settings: bpy.types.PropertyGroup, mesh: bpy.types.Mesh) -> numpy.ndarray:
    # The transform that took all the anchors from where they were, or none: an edited mesh keeps
    # its lines where they are.
    whole = numpy.eye(4)
    if not settings.is_property_set("anchors") or max(settings.anchors) >= len(mesh.vertices):
        return whole
    before = numpy.array(settings.anchors_at).reshape(-1, 3)
    after = numpy.array([mesh.vertices[anchor].co for anchor in settings.anchors])
    close = _MOVED_TOGETHER * float(numpy.ptp(after, axis=0).max())
    if numpy.allclose(before, after, rtol=0, atol=close):
        return whole
    given = numpy.hstack((before, numpy.ones((_ANCHORS, 1))))
    found = numpy.linalg.lstsq(given, after, rcond=1e-6)[0]
    if numpy.abs(given @ found - after).max() <= close:
        whole[:3] = found.T
    return whole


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
