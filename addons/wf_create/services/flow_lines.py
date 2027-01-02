# The lines the user draws over a mesh for its quads to follow. They are saved on the original, in
# its own space, together with where a few of its vertices were: a new origin or an applied
# transform moves those, and the lines go along.
from collections.abc import Sequence
from dataclasses import dataclass

import bpy
import numpy
from mathutils import Matrix

from ..core.mirror import AXES, Plane
from .mesh_data import vertex_positions
from .polylines import Line, resampled, smoothed
from .surface_drawn import kept_part, repeated

_ANCHORS = 8
# How far, on a mesh one unit large, the vertices may be from where one transform takes them all.
_MOVED_TOGETHER = 1e-4
_CALM = 6
# A mirror turned more than this, as the sine, lies across no axis any more.
_SLANTED = 0.01


@dataclass(frozen=True)
class Reach:
    # How close is close, seen in the scene, which may stretch the mesh more one way than another.
    distance: float
    to_scene: numpy.ndarray

    def away(self, ways: numpy.ndarray) -> numpy.ndarray:
        return numpy.linalg.norm(ways @ self.to_scene.T, axis=-1)


@dataclass(frozen=True)
class Drawn(Line):
    # The mirrors that repeat it: the ones that were on when it was drawn. Turning one off later
    # does not take the other side away.
    mirrors: tuple[Plane, ...] = ()
    # Whether it divides the mesh instead of leading the edges.
    cut: bool = False
    # Of a cut, whether it was drawn around a place, which stays whole.
    around: bool = False
    # Of a cut, whether it goes through another wall of the same thing as the one before it.
    behind: bool = False


def read_lines(source: bpy.types.Object) -> list[Drawn]:
    settings = source.wf_create_retopology
    if not settings.lines:
        return []
    moved = _movement(settings, source.data)
    return [
        Drawn(
            _places(line) @ moved[:3, :3].T + moved[:3, 3],
            line.closed,
            _mirrors_of(line, source, moved),
            line.cut,
            line.around,
            line.behind,
        )
        for line in settings.lines
    ]


def lines_in_engine(source: bpy.types.Object, to_local: Matrix, on: Sequence[Plane]) -> list[Line]:
    # The quads of a mirror that is on are made on the side it keeps and reflected. What was drawn
    # with it is reflected there; what was drawn on one side alone counts only where quads are made.
    to_engine = numpy.array(to_local.inverted())
    found: list[Line] = []
    for line in read_lines(source):
        if line.cut:
            continue
        parts: list[Line] = [line]
        for plane in line.mirrors:
            if plane not in on:
                parts = [part for each in parts for part in repeated(each, plane)]
        for plane in on:
            if plane not in line.mirrors:
                parts = [part for each in parts for part in kept_part(each, plane)]
        found += parts
    return [
        Line(line.points @ to_engine[:3, :3].T + to_engine[:3, 3], line.closed) for line in found
    ]


def add_line(source: bpy.types.Object, line: Line, reach: Reach, *, mirrored: bool = True) -> None:
    # An end this close to a mirror reaches it, and one this close to another line continues it.
    mirrors = mirrors_on(source) if mirrored else ()
    line = line if line.closed else _to_the_mirrors(line, mirrors, reach)
    others = read_lines(source)
    for number in range(len(others) - 1, -1, -1):
        if others[number].cut or others[number].mirrors != mirrors:
            continue
        together = _continued(others[number], line, reach)
        if together is not None:
            line = together
            del others[number]
    store_lines(source, [*others, Drawn(line.points, line.closed, mirrors)])


def clear_lines(source: bpy.types.Object, *, cuts: bool = False) -> None:
    # The cuts, or the lines that lead the edges.
    store_lines(source, [line for line in read_lines(source) if line.cut is not cuts])


def cut_at(points: numpy.ndarray, tip: numpy.ndarray, reach: Reach) -> numpy.ndarray:
    # The line up to where it last came close to the tip and then the tip, without what went past.
    away = reach.away(points - tip)
    beyond = numpy.flatnonzero(away > reach.distance)
    near = int(beyond[-1]) + 1 if len(beyond) else 0
    if near == len(points):
        return numpy.concatenate((points, tip[None]))
    closest = near + int(away[near:].argmin())
    return numpy.concatenate((points[: max(closest, 1)], tip[None]))


def calmed(points: numpy.ndarray, closed: bool, spacing: float, seen: bpy.types.Object) -> Line:
    # What the hand drew without its shakes, back on the surface.
    line = Line(numpy.concatenate((points, points[:1])) if closed else points, closed)
    line = smoothed(resampled(line, spacing), _CALM)
    on_mesh = [seen.closest_point_on_mesh(place)[1][:] for place in line.points.tolist()]
    return Line(numpy.array(on_mesh), closed)


def mirrors_on(source: bpy.types.Object) -> tuple[Plane, ...]:
    settings = source.wf_create_retopology
    return tuple(
        Plane(axis, settings.mirror_at[axis], -1 if settings.mirror_below[axis] else 1)
        for axis in range(len(AXES))
        if settings.mirror[axis]
    )


def _mirrors_of(
    line: bpy.types.PropertyGroup, source: bpy.types.Object, moved: numpy.ndarray
) -> tuple[Plane, ...]:
    settings = source.wf_create_retopology
    on = {plane.axis: plane for plane in mirrors_on(source)}
    # Lines saved before each one had mirrors of its own follow those of the mesh.
    if not line.is_property_set("mirror"):
        return tuple(on.values())
    places = line.mirror_at if line.is_property_set("mirror_at") else settings.mirror_at
    own = (Plane(axis, places[axis]) for axis in range(len(AXES)) if line.mirror[axis])
    found = {plane.axis: plane for plane in (_moved(plane, moved) for plane in own) if plane}
    # The middle of an edited mesh is found again, and a mirror that is on goes there.
    return tuple(on.get(axis, found[axis]) for axis in sorted(found))


def _moved(plane: Plane, moved: numpy.ndarray) -> Plane | None:
    # None where it does not lie across an axis any more.
    way = moved[:3, plane.axis]
    axis = int(numpy.abs(way).argmax())
    along = float(way[axis])
    if abs(along) < _SLANTED:
        # Nothing tells where the third axis of a flat mesh went.
        return plane
    others = numpy.concatenate((numpy.delete(way, axis), numpy.delete(moved[axis, :3], plane.axis)))
    if numpy.abs(others).max() > _SLANTED * abs(along):
        return None
    return Plane(axis, along * plane.place + float(moved[axis, 3]))


def store_lines(source: bpy.types.Object, lines: Sequence[Drawn]) -> None:
    settings = source.wf_create_retopology
    settings.lines.clear()
    for line in lines:
        saved = settings.lines.add()
        saved.closed, saved.cut = line.closed, line.cut
        saved.around, saved.behind = line.around, line.behind
        # Also where there is none: a line without this follows the mirrors of the mesh.
        saved.mirror = (False, False, False)
        for plane in line.mirrors:
            saved.mirror[plane.axis] = True
            saved.mirror_at[plane.axis] = plane.place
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


def _to_the_mirrors(line: Line, planes: Sequence[Plane], reach: Reach) -> Line:
    points = line.points
    for plane in planes:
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
