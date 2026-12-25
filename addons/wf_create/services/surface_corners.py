# The strong corners and creases of a shape as lines, told from the marks of use, and what they do
# to the quads: how near each vertex is to one.
from collections.abc import Sequence

import numpy
from mathutils.bvhtree import BVHTree

from .polylines import Line, point_tree, resampled, samples, tangents
from .surface_lines import Reading, bent_lines, surface_curvature
from .surface_topology import Surface

# Lengths are in quads. Lines are read closer than the ones that guide the flow alone: the two
# corners of a metal plate are less than a quad apart.
_BLUR = 2
_READING = Reading(
    weak_bend=0.22,
    clear_bend=0.31,
    shortest_piece=1.0,
    gap=5.0,
    ring_gap=10.0,
    facing=0.8,
    facing_near=0.5,
    detour=1.25,
)
_BEND, _SHORTEST = 0.6, 7.0
# Both sides of a scratch are at the same height and face the same way, however deep it is. This far
# to each side, a corner turns the surface by more degrees or lifts it by more of a quad.
_ASIDE, _TURN, _STEP = 1.5, 9.0, 0.12
# A line this long is no scratch. One as long as the second stands alone, and a shorter one has to
# end beside another.
_LONG, _ALONE, _MEETS = 18.0, 14.0, 2.0
# A line that comes back this close beside itself goes around a mark, which is half as long. Sooner
# than so far along it, it is only bending.
_BACK, _BENDING = 1.5, 4.0
# Past this a longer line is not a more important one.
_LONGEST = 40.0
_MOSTLY = 0.6
_STEP_ALONG = 1 / 4


def strong_corners(surface: Surface, quad: float) -> list[Line]:
    # The most important first.
    curvature, vertices = surface_curvature(surface, _BLUR), point_tree(surface.points)
    walls = surface.tree()
    found = []
    for line, bend in bent_lines(surface, curvature, quad, vertices, _READING):
        length = _reach(line, quad) / quad
        if bend < _BEND or length < _SHORTEST:
            continue
        if length > _LONG or _changes_sides(walls, line, quad):
            found.append((bend * min(length, _LONGEST), line))
    found.sort(key=lambda entry: -entry[0])
    return _connected([line for _, line in found], quad)


def _reach(line: Line, quad: float) -> float:
    if not line.closed:
        return line.length
    places = resampled(line, quad / 2).points
    apart = numpy.abs(numpy.subtract.outer(numpy.arange(len(places)), numpy.arange(len(places))))
    along = numpy.minimum(apart, len(places) - apart) * line.length / len(places)
    away = numpy.linalg.norm(places[:, None] - places[None], axis=2)
    beside = ((along > _BENDING * quad) & (away < _BACK * quad)).any(axis=1)
    return line.length / 2 if beside.mean() > _MOSTLY else line.length


def _changes_sides(walls: BVHTree, line: Line, quad: float) -> bool:
    even = resampled(line, quad / 2)
    turns, steps = [], []
    for place, way in zip(even.points, tangents(even), strict=True):
        up = numpy.array(walls.find_nearest(place.tolist())[1])
        # On the edge itself the surface may face anywhere: what counts is the ground around it.
        for _ in range(2):
            aside = _ASIDE * quad * numpy.cross(up, way)
            hits = [walls.find_nearest((place + shift).tolist()) for shift in (aside, -aside)]
            (left, left_up), (right, right_up) = (map(numpy.array, hit[:2]) for hit in hits)
            up = (left_up + right_up) / 2
        turns.append(numpy.degrees(numpy.arccos(numpy.clip(left_up @ right_up, -1, 1))))
        steps.append(abs((left - right) @ up))
    return bool(numpy.median(turns) > _TURN or numpy.median(steps) > _STEP * quad)


def _connected(lines: list[Line], quad: float) -> list[Line]:
    sure = [line.closed or line.length > _ALONE * quad for line in lines]
    while any(sure) and not all(sure):
        places, _ = samples(
            [line for line, kept in zip(lines, sure, strict=True) if kept], _STEP_ALONG * quad
        )
        tree = point_tree(places)
        before = sum(sure)
        sure = [
            kept or min(tree.find(line.points[end])[2] for end in (0, -1)) < _MEETS * quad
            for line, kept in zip(lines, sure, strict=True)
        ]
        if sum(sure) == before:
            break
    return [line for line, kept in zip(lines, sure, strict=True) if kept]


def nearness(
    points: numpy.ndarray, lines: Sequence[Line], quad: float, whole: float, none: float
) -> numpy.ndarray:
    # 1 up to `whole` quads away from the lines, and less and less until 0 at `none`.
    places, _ = samples(lines, _STEP_ALONG * quad)
    if not len(places):
        return numpy.zeros(len(points))
    tree = point_tree(places)
    away = numpy.array([tree.find(place)[2] for place in points.tolist()]) / quad
    share = numpy.clip((none - away) / (none - whole), 0, 1)
    return share * share * (3 - 2 * share)
