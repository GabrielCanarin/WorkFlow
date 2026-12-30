# The strong corners and creases of a shape as lines, told from the marks of use, and how much the
# surface bends along each one.
from collections.abc import Sequence
from functools import cached_property
from itertools import pairwise

import numpy

from .polylines import Line, Spots, point_tree, resampled, samples, tangents
from .surface_drawn import stretches
from .surface_lines import Curvature, Net, Reading, bent_lines, surface_curvature
from .surface_topology import Surface, Walls, cross, unit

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
# A corner rounded over more than a quad is only seen in quads so many times as wide. It has to turn
# the surface by so many degrees, and mostly run where no other line does.
_BROAD, _BROAD_BEND, _APART, _MOSTLY_FREE = (2.0, 3.0), 25.0, 1.5, 0.5
# A line is cut where it turns by more than about 32 degrees within these many half quads, right
# where it turns the most, and never twice in less than the second.
_REACH, _TURNING, _HALF, _SHARPER, _BETWEEN = 6, 32.0, 3, 0.75, 4
# In quads and in degrees: a piece this long is held however little it bends, and a shorter one has
# to bend this much.
_HELD_LONG, _HELD_BEND = 14.0, 35.0
# How far to each side the bend is read, in quads.
_BESIDE = 0.75
# As a cosine: two sides that face the same way.
_SAME = 0.99


class Shape:
    # A surface with what is known of it before its corners are read, however wide the quads are.
    def __init__(self, surface: Surface) -> None:
        self.net, self.walls = Net(surface), surface.tree()

    @cached_property
    def curvature(self) -> Curvature:
        return surface_curvature(self.net.surface, _BLUR)


def strong_corners(shape: Shape, quad: float) -> list[Line]:
    # The most important first.
    walls, found = shape.walls, []
    for line, bend in bent_lines(shape.net, shape.curvature, quad, _READING):
        length = _reach(line, quad) / quad
        if bend < _BEND or length < _SHORTEST:
            continue
        if length > _LONG or _changes_sides(walls, line, quad):
            found.append((bend * min(length, _LONGEST), line))
    found.sort(key=lambda entry: -entry[0])
    return _connected([line for _, line in found], quad)


def broad_corners(shape: Shape, quad: float, known: Sequence[Line]) -> list[Line]:
    found: list[Line] = []
    walls, places = shape.walls, samples(known, quad / 2)[0]
    tree = point_tree(places)
    for wide in (time * quad for time in _BROAD):
        lines = strong_corners(shape, wide)
        for line in sorted(lines, key=lambda line: -line.length):
            even = resampled(line, quad / 2)
            free = _away_from(tree, even.points) > _APART * wide
            if free.mean() < _MOSTLY_FREE:
                continue
            parts = [
                part
                for part in stretches(even, free)
                if part.length > _SHORTEST * wide and bend_of(part, walls, wide) > _BROAD_BEND
            ]
            found += parts
            if parts:
                places = numpy.concatenate((places, *(part.points for part in parts)))
                tree = point_tree(places)
    return found


def held(lines: Sequence[Line], walls: Walls, quad: float) -> list[Line]:
    # The straight pieces of the lines that are worth a row of their own.
    return [
        piece
        for line in lines
        for piece in _pieces(line, quad)
        if piece.closed
        or piece.length > _HELD_LONG * quad
        or bend_of(piece, walls, quad) > _HELD_BEND
    ]


def bend_of(line: Line, walls: Walls, quad: float) -> float:
    # In degrees, from one side of the line to the other.
    bends, _ = _both_sides(walls, line, quad, _BESIDE)
    return float(numpy.median(bends))


def _pieces(line: Line, quad: float) -> list[Line]:
    points = resampled(line, quad / 2).points
    if line.closed or len(points) < 2 * _REACH + 2:
        return [line]
    sharp = numpy.zeros(len(points), dtype=bool)
    sharp[_REACH:-_REACH] = _cosines(points, _REACH) < numpy.cos(numpy.radians(_TURNING))
    turn = numpy.ones(len(points))
    turn[_HALF:-_HALF] = _cosines(points, _HALF)
    cuts: list[int] = []
    for run in numpy.split(numpy.arange(len(points)), numpy.flatnonzero(numpy.diff(sharp)) + 1):
        if not sharp[run[0]]:
            continue
        picked: list[int] = []
        for spot in run[turn[run].argsort()].tolist():
            if turn[spot] <= _SHARPER and all(abs(spot - other) > _BETWEEN for other in picked):
                picked.append(spot)
        cuts += sorted(picked)
    ends = [0, *cuts, len(points) - 1]
    return [
        Line(points[start : end + 1])
        for start, end in pairwise(ends)
        if end - start > _HALF or end == ends[-1]
    ]


def _cosines(points: numpy.ndarray, reach: int) -> numpy.ndarray:
    # Between the way to each point and the way on from it.
    ahead = unit(points[2 * reach :] - points[reach:-reach])
    return (ahead * unit(points[reach:-reach] - points[: -2 * reach])).sum(axis=1)


def _away_from(places: Spots, points: numpy.ndarray) -> numpy.ndarray:
    # How far each point is from the nearest of the places.
    return places.nearest(points)[1] if len(places) else numpy.full(len(points), numpy.inf)


def _reach(line: Line, quad: float) -> float:
    if not line.closed:
        return line.length
    places = resampled(line, quad / 2).points
    apart = numpy.abs(numpy.subtract.outer(numpy.arange(len(places)), numpy.arange(len(places))))
    along = numpy.minimum(apart, len(places) - apart) * line.length / len(places)
    away = numpy.linalg.norm(places[:, None] - places[None], axis=2)
    beside = ((along > _BENDING * quad) & (away < _BACK * quad)).any(axis=1)
    return line.length / 2 if beside.mean() > _MOSTLY else line.length


def _changes_sides(walls: Walls, line: Line, quad: float) -> bool:
    turns, steps = _both_sides(walls, line, quad, _ASIDE)
    return bool(numpy.median(turns) > _TURN or numpy.median(steps) > _STEP * quad)


def _both_sides(
    walls: Walls, line: Line, quad: float, far: float
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # How much the surface turns, in degrees, and how high it steps, so many quads to each side.
    even = resampled(line, quad / 2)
    places, ways = even.points, tangents(even)
    _, up = _nearest(walls, places)
    # On the edge itself the surface may face anywhere: what counts is the ground around it.
    for _ in range(2):
        aside = far * quad * cross(up, ways)
        (left, left_up), (right, right_up) = (
            _nearest(walls, places + shift) for shift in (aside, -aside)
        )
        alike = (left_up * right_up).sum(axis=1)
        # Exactly on an edge both may have found the same wall, and one looked past it.
        past = _past_the_edge(places, aside, left) + _past_the_edge(places, -aside, right)
        up = (left_up + right_up) / 2 + numpy.where((alike > _SAME)[:, None], past, 0.0)
    turns = numpy.degrees(numpy.arccos(numpy.clip(alike, -1, 1)))
    return turns, numpy.abs(((left - right) * up).sum(axis=1))


def _nearest(walls: Walls, places: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The nearest place of the walls to each one, and the way they face there.
    found, ways, _, _ = walls.nearest(places)
    return found.astype(float), ways.astype(float)


def _past_the_edge(
    places: numpy.ndarray, aside: numpy.ndarray, found: numpy.ndarray
) -> numpy.ndarray:
    gap, reach = places + aside - found, numpy.linalg.norm(aside, axis=1)
    away = numpy.linalg.norm(gap, axis=1)
    past = away > reach / 2
    return numpy.where(past[:, None], gap / numpy.where(past, away, 1.0)[:, None], 0.0)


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
    away = _away_from(point_tree(samples(lines, _STEP_ALONG * quad)[0]), points) / quad
    share = numpy.clip((none - away) / (none - whole), 0, 1)
    return share * share * (3 - 2 * share)
