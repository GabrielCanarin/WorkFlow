# The lines over a mesh as the screen shows them: what the user drew, and the reflections, which lie
# on the mesh there. The sides of a mesh are seldom exact reflections, and a line that was only
# reflected would sink into the other one.
from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace

import bpy
import numpy
from mathutils import Vector

from ..core.mirror import Plane
from .cut_sides import walls_of
from .flow_lines import Drawn, Reach, mirrors_on, read_lines, store_lines
from .polylines import Line, reflected

# How far outside the mesh, beside how large it is, the surface under a reflection is looked for, up
# to more than the sides of one that is mirrored differ. Then how far from there it may be: farther
# away the other side has nothing there.
_OUTSIDE, _FAR = (0, 0.0025, 0.005, 0.01, 0.02), 0.04
# As a share of its length: a line that ends this close to a mirror ends on it.
_TOUCHES = 1e-4


@dataclass(frozen=True)
class ShownLine(Line):
    # A reflection has the number of its line, and so has a cut through the wall behind another.
    number: int = 0
    # Which of the reflections it is, or 0.
    copy: int = 0
    cut: bool = False
    around: bool = False
    behind: bool = False
    # Whether it is only whole together with its reflections, as a cut that goes over a mirror.
    joined: bool = False


def shown_lines(source: bpy.types.Object, seen: bpy.types.Object) -> list[ShownLine]:
    # As they were drawn, and then the reflections. `seen` is the mesh on screen.
    found, copies = [], []
    for number, walls in enumerate(walls_of(read_lines(source))):
        for line in walls:
            kind = line.cut, line.around, line.behind, _is_joined(line)
            found.append(ShownLine(line.points, line.closed, number, 0, *kind))
            copies += [
                replace(found[-1], points=points, copy=copy)
                for copy, points in enumerate(_reflections(line, line.mirrors, seen), 1)
            ]
    return found + copies


def reflections(
    source: bpy.types.Object, points: numpy.ndarray, seen: bpy.types.Object
) -> list[numpy.ndarray]:
    # What the mirrors that are on repeat of a line that is still being drawn.
    return _reflections(Line(points), mirrors_on(source), seen)


def remove_lines(
    source: bpy.types.Object, lines: Sequence[ShownLine], chosen: Collection[int]
) -> None:
    # chosen: of the lines shown. What is left of one goes on alone, on its own side.
    taken = {lines[index].number for index in chosen}
    left = []
    for number, walls in enumerate(walls_of(read_lines(source))):
        if number not in taken:
            left += walls
            continue
        alone = [
            line
            for index, line in enumerate(lines)
            if line.number == number and index not in chosen
        ]
        left += [
            Drawn(line.points, line.closed, cut=line.cut, around=line.around, behind=line.behind)
            for line in sorted(alone, key=lambda line: line.copy)
        ]
    store_lines(source, left)


def lines_near(
    lines: Sequence[ShownLine], place: Vector, reach: Reach, *, mirrored: bool = True
) -> set[int]:
    # The one that passes here, with its reflections or alone.
    here = numpy.array(place)
    found = _nearest([_foot(line.points, here, reach) for line in lines], here, reach)
    if found is None:
        return set()
    number, copy = lines[found].number, lines[found].copy
    everywhere = mirrored or lines[found].joined
    return {
        index
        for index, line in enumerate(lines)
        if line.number == number and (everywhere or line.copy == copy)
    }


def landing(
    lines: Sequence[Line], mirrors: Sequence[Plane], place: Vector, reach: Reach
) -> numpy.ndarray | None:
    # Where a line that starts or ends here meets one already drawn, or a mirror. The open end of a
    # line comes first, because the new one goes on from there.
    here = numpy.array(place)
    ends = [line.points[end] for line in lines if not line.closed for end in (0, -1)]
    feet = [_foot(line.points, here, reach) for line in lines]
    for plane in mirrors:
        foot = here.copy()
        foot[plane.axis] = plane.place
        feet.append(foot)
    for places in (ends, feet):
        found = _nearest(places, here, reach)
        if found is not None:
            return places[found]
    return None


def _is_joined(line: Drawn) -> bool:
    if not line.cut or line.closed:
        return False
    ends, room = line.points[[0, -1]], _TOUCHES * line.length
    return any(
        bool((numpy.abs(ends[:, plane.axis] - plane.place) < room).any()) for plane in line.mirrors
    )


def _reflections(
    line: Line, mirrors: Sequence[Plane], seen: bpy.types.Object
) -> list[numpy.ndarray]:
    # With each copy, how its surface is turned from the one under the line.
    copies = [(line.points, numpy.ones(3))]
    for plane in mirrors:
        turn = numpy.where(numpy.arange(3) == plane.axis, -1, 1)
        copies += [(reflected(copy, plane), turned * turn) for copy, turned in copies]
    del copies[0]
    if copies and seen.data.polygons:
        facing = [seen.closest_point_on_mesh(place)[2][:] for place in line.points.tolist()]
        copies = [
            (_laid(copy, numpy.array(facing) * turned, seen), turned) for copy, turned in copies
        ]
    # The reflection of a ring turns the other way, so that its inside stays on the same hand.
    return [copy[::-1] if line.closed and turned.prod() < 0 else copy for copy, turned in copies]


def _laid(points: numpy.ndarray, facing: numpy.ndarray, seen: bpy.types.Object) -> numpy.ndarray:
    size = float(numpy.ptp(numpy.array(seen.bound_box), axis=0).max())
    places = [
        _nearest_facing(Vector(place), Vector(way), size, seen)
        for place, way in zip(points.tolist(), facing.tolist(), strict=True)
    ]
    return numpy.array(places)


def _nearest_facing(
    here: Vector, facing: Vector, size: float, seen: bpy.types.Object
) -> tuple[float, ...]:
    # The other wall of a thin cloth may be the closest one: then it is looked for from outside, and
    # from no farther than it takes, because what is near there may be another part of the mesh.
    for share in _OUTSIDE:
        start = here + share * size * facing
        found, place, normal, _ = seen.closest_point_on_mesh(start, distance=_FAR * size)
        if found and normal.dot(facing) > 0:
            return place[:]
    return here[:]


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
