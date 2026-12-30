# The lines the user draws over a mesh for its quads to follow. They are saved on the original, in
# its own space, together with where a few of its vertices were: a new origin or an applied
# transform moves those, and the lines go along.
from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace

import bpy
import numpy
from mathutils import Matrix, Vector

from ..core.mirror import Plane
from .mesh_data import vertex_positions
from .polylines import Line, reflected, resampled, smoothed
from .surface_drawn import kept_part, repeated

_ANCHORS = 8
# How far, on a mesh one unit large, the vertices may be from where one transform takes them all.
_MOVED_TOGETHER = 1e-4
_CALM = 6
# How far outside the mesh, beside how large it is, the surface under a reflection is looked for, up
# to more than the sides of one that is mirrored differ.
_OUTSIDE = (0, 0.0025, 0.005, 0.01, 0.02)


@dataclass(frozen=True)
class Reach:
    # How close is close, seen in the scene, which may stretch the mesh more one way than another.
    distance: float
    to_scene: numpy.ndarray

    def away(self, ways: numpy.ndarray) -> numpy.ndarray:
        return numpy.linalg.norm(ways @ self.to_scene.T, axis=-1)


@dataclass(frozen=True)
class Drawn(Line):
    # The axes of the mirrors that reflect it: the ones that were on when it was drawn. Turning a
    # mirror off later does not take the other side away.
    axes: tuple[int, ...] = ()


def read_lines(source: bpy.types.Object) -> list[Drawn]:
    settings = source.wf_create_retopology
    if not settings.lines:
        return []
    moved = _movement(settings, source.data)
    return [
        Drawn(
            _places(line) @ moved[:3, :3].T + moved[:3, 3],
            line.closed,
            # Lines saved before each one had its own mirror follow the one of the mesh.
            _axes(line.mirror if line.is_property_set("mirror") else settings.mirror),
        )
        for line in settings.lines
    ]


def shown_lines(source: bpy.types.Object) -> list[Drawn]:
    # As they were drawn, and then the reflections.
    return [line for _, line in _numbered(source)]


def lines_in_engine(source: bpy.types.Object, to_local: Matrix) -> list[Line]:
    # The quads of a mirror that is on are made on the side it keeps and reflected. What was drawn
    # with it is reflected there; what was drawn on one side alone counts only where quads are made.
    settings = source.wf_create_retopology
    to_engine = numpy.array(to_local.inverted())
    found: list[Line] = []
    for line in read_lines(source):
        parts: list[Line] = [line]
        for plane in _planes(source):
            if settings.mirror[plane.axis] == (plane.axis in line.axes):
                continue
            change = kept_part if settings.mirror[plane.axis] else repeated
            parts = [part for each in parts for part in change(each, plane)]
        found += parts
    return [
        Line(line.points @ to_engine[:3, :3].T + to_engine[:3, 3], line.closed) for line in found
    ]


def add_line(source: bpy.types.Object, line: Line, reach: Reach, *, mirrored: bool = True) -> None:
    # An end this close to a mirror reaches it, and one this close to another line continues it.
    planes = _mirrors(source) if mirrored else []
    line = line if line.closed else _to_the_mirrors(line, planes, reach)
    axes = tuple(plane.axis for plane in planes)
    others = read_lines(source)
    for number in range(len(others) - 1, -1, -1):
        together = _continued(others[number], line, reach) if others[number].axes == axes else None
        if together is not None:
            line = together
            del others[number]
    _store(source, [*others, Drawn(line.points, line.closed, axes)])


def remove_lines(source: bpy.types.Object, chosen: Collection[int]) -> None:
    # Of the ones shown. What is left of a line goes on alone, on its own side.
    numbered = _numbered(source)
    taken = {numbered[index][0] for index in chosen}
    left = []
    for number, line in enumerate(read_lines(source)):
        if number not in taken:
            left.append(line)
            continue
        left += [
            replace(copy, axes=())
            for index, (of, copy) in enumerate(numbered)
            if of == number and index not in chosen
        ]
    _store(source, left)


def clear_lines(source: bpy.types.Object) -> None:
    _store(source, [])


def lines_near(
    source: bpy.types.Object, place: Vector, reach: Reach, *, mirrored: bool = True
) -> set[int]:
    # Of the ones shown, the one that passes here with its reflections, or alone.
    numbered, here = _numbered(source), numpy.array(place)
    found = _nearest([_foot(line.points, here, reach) for _, line in numbered], here, reach)
    if found is None:
        return set()
    if not mirrored:
        return {found}
    return {index for index, (number, _) in enumerate(numbered) if number == numbered[found][0]}


def landing(
    source: bpy.types.Object, place: Vector, reach: Reach, *, mirrored: bool = True
) -> numpy.ndarray | None:
    # Where a line that starts or ends here meets one already drawn, or a mirror. The open end of a
    # line comes first, because the new one goes on from there.
    here = numpy.array(place)
    lines = shown_lines(source)
    ends = [line.points[end] for line in lines if not line.closed for end in (0, -1)]
    feet = [_foot(line.points, here, reach) for line in lines]
    for plane in _mirrors(source) if mirrored else []:
        foot = here.copy()
        foot[plane.axis] = plane.place
        feet.append(foot)
    for places in (ends, feet):
        found = _nearest(places, here, reach)
        if found is not None:
            return places[found]
    return None


def shown_on(source: bpy.types.Object, seen: bpy.types.Object) -> list[numpy.ndarray]:
    # The places of the lines shown, with the reflections on the mesh on screen. The sides of a mesh
    # are seldom exact reflections, and a line would sink into the other one.
    lines = read_lines(source)
    places = [line.points for line in lines]
    for number, line in _numbered(source)[len(lines) :]:
        places.append(_laid(lines[number], line.points, seen))
    return places


def reflections(
    source: bpy.types.Object, points: numpy.ndarray, seen: bpy.types.Object
) -> list[numpy.ndarray]:
    # What the mirrors that are on repeat of a line that is still being drawn.
    copies = [points]
    for plane in _mirrors(source):
        copies += [reflected(copy, plane) for copy in copies]
    return [_laid(Line(points), copy, seen) for copy in copies[1:]]


def _laid(line: Line, copy: numpy.ndarray, seen: bpy.types.Object) -> numpy.ndarray:
    # Along the axes it was reflected across, its surface faces the other way.
    turned = Vector(numpy.where(numpy.isclose(line.points, copy).all(axis=0), 1, -1))
    size = float(numpy.ptp(numpy.array(seen.bound_box), axis=0).max())
    places = []
    for drawn, here in zip(line.points.tolist(), copy.tolist(), strict=True):
        facing = seen.closest_point_on_mesh(drawn)[2] * turned
        places.append(_nearest_facing(Vector(here), facing, size, seen))
    return numpy.array(places)


def _nearest_facing(
    here: Vector, facing: Vector, size: float, seen: bpy.types.Object
) -> tuple[float, ...]:
    # The other wall of a thin cloth may be the closest one: then it is looked for from outside, and
    # from no farther than it takes, because what is near there may be another part of the mesh.
    for share in _OUTSIDE:
        found, place, normal, _ = seen.closest_point_on_mesh(here + share * size * facing)
        if found and normal.dot(facing) > 0:
            return place[:]
    return here[:]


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


def _numbered(source: bpy.types.Object) -> list[tuple[int, Drawn]]:
    # A reflection has the number of its line.
    lines = list(enumerate(read_lines(source)))
    for plane in _planes(source):
        lines += [
            (number, replace(line, points=reflected(line.points, plane)))
            for number, line in lines
            if plane.axis in line.axes
        ]
    return lines


def _planes(source: bpy.types.Object) -> list[Plane]:
    settings = source.wf_create_retopology
    return [
        Plane(axis, settings.mirror_at[axis], -1 if settings.mirror_below[axis] else 1)
        for axis in range(3)
    ]


def _mirrors(source: bpy.types.Object) -> list[Plane]:
    on = _axes(source.wf_create_retopology.mirror)
    return [plane for plane in _planes(source) if plane.axis in on]


def _axes(mirror: Sequence[bool]) -> tuple[int, ...]:
    return tuple(axis for axis, on in enumerate(mirror) if on)


def _store(source: bpy.types.Object, lines: Sequence[Drawn]) -> None:
    settings = source.wf_create_retopology
    settings.lines.clear()
    for line in lines:
        saved = settings.lines.add()
        saved.closed = line.closed
        saved.mirror = [axis in line.axes for axis in range(3)]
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
