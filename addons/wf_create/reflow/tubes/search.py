# Thin round tubes in a mesh, found from its shape alone: where the middles of the largest balls
# inside gather along a line and the walls stand all round it. That holds too where one side of the
# tube has grown into a body.
import ctypes
from dataclasses import dataclass
from functools import cached_property

import numpy

from ..native import LIBRARY, THREADS, address, as_doubles, as_indices
from .cells import Cells

# In quads: the radius of the largest and the thinnest tube, and of the largest ball looked for.
_THICKEST, _THINNEST, _LARGEST_BALL = 1.3, 0.1, 3.0
# In degrees, how far apart two points are at least, seen from the middle of the ball between them.
_BUMP = 60.0
# How many steps a line is followed at first, and how much further each time it is not at its end.
_STEPS, _FURTHER, _MOST_STEPS = 150, 40, 30_000
_FEWEST_STEPS = 8
# A turn of a ring has at least this many steps.
_TURN = 12
# In its own radii: how long a line is a tube, and how long where a round tip closes one end.
_LONG, _LONG_WITH_TIP = 8.0, 3.0
# The share of the directions round the line with a wall, for a long tube and for a short one.
_WALLS, _WALLS_WITH_TIP = 0.8, 0.95


@dataclass(frozen=True)
class TubeLine:
    points: numpy.ndarray
    radii: numpy.ndarray
    # The share of the directions round the line in which there is a wall.
    walls: numpy.ndarray
    closed: bool
    # For the first and the last end, where a round tip closes it.
    tips: tuple[numpy.ndarray | None, numpy.ndarray | None]

    @cached_property
    def radius(self) -> float:
        return numpy.median(self.radii)

    @cached_property
    def length(self) -> float:
        # In its own radii.
        steps = numpy.linalg.norm(numpy.diff(self.points, axis=0), axis=1)
        return steps.sum() / self.radius

    @property
    def uneven(self) -> float:
        # How far the radii are spread, as a share of the radius.
        return float(numpy.std(self.radii) / self.radius)

    @property
    def is_tube(self) -> bool:
        walls, length = numpy.median(self.walls), self.length
        if walls <= _WALLS:
            return False
        ends = any(tip is not None for tip in self.tips)
        short = length > _LONG_WITH_TIP and ends and walls > _WALLS_WITH_TIP and self.uneven < 0.2
        return length > _LONG or short


def tube_lines(points: numpy.ndarray, normals: numpy.ndarray, quad: float) -> list[TubeLine]:
    radii = _largest_balls(points, normals, _LARGEST_BALL * quad)
    thin = (radii < _THICKEST * quad) & (radii > _THINNEST * quad)
    if not thin.any():
        return []
    middles = points[thin] - radii[thin][:, None] * normals[thin]
    lines = _MiddleLines(middles, normals[thin], radii[thin], quad / 2).all()
    walls = Cells(points, quad / 2)
    ended = [_with_tips(line, points, normals, walls) for line in lines]
    return [line for line in ended if line.is_tube]


def _largest_balls(points: numpy.ndarray, normals: numpy.ndarray, most: float) -> numpy.ndarray:
    points, normals = as_doubles(points), as_doubles(normals)
    radii = numpy.empty(len(points))
    LIBRARY.tubes_largest_balls(
        len(points),
        address(points),
        address(normals),
        ctypes.c_double(most),
        ctypes.c_double(numpy.cos(numpy.radians(_BUMP))),
        address(radii),
        THREADS,
    )
    return radii


class _MiddleLines:
    # The lines along which the middles of the balls gather.
    def __init__(
        self, middles: numpy.ndarray, facing: numpy.ndarray, radii: numpy.ndarray, cell: float
    ) -> None:
        self._middles, self._radii = as_doubles(middles), as_doubles(radii)
        self._cells = Cells(self._middles, cell)
        self._free = LIBRARY.tubes_cloud_free
        self._cloud = ctypes.c_void_p(
            LIBRARY.tubes_cloud_new(
                len(middles),
                address(self._middles),
                address(as_doubles(facing)),
                address(self._radii),
                ctypes.c_double(cell),
            )
        )

    def __del__(self) -> None:
        self._free(self._cloud)

    def all(self) -> list[TubeLine]:
        lines, at = [], 0
        order = as_indices(numpy.random.default_rng(0).permutation(len(self._middles)))
        while True:
            at = LIBRARY.tubes_cloud_next_start(self._cloud, address(order), at)
            if at >= len(order):
                return lines
            line = self._line_from(order[at])
            if line is not None:
                lines.append(line)
            at += 1

    def _line_from(self, start: int) -> TubeLine | None:
        radius = self._radii[start]
        place, way = self._start(start)
        steps, closed = self._walked(place, way, radius)
        if not closed:
            back, _ = self._walked(place, -way, radius)
            steps, closed = _once_round(numpy.concatenate((back[::-1], steps)), radius)
        if len(steps) < _FEWEST_STEPS:
            self._close(place, 1.2 * radius)
            return None
        for step in steps:
            self._close(step[:3], 1.6 * step[3])
        return TubeLine(steps[:, :3], steps[:, 3], steps[:, 4], closed, (None, None))

    def _start(self, start: int) -> tuple[numpy.ndarray, numpy.ndarray]:
        # The mean of the middles round this one with a radius like it, and the way they stand in a
        # row.
        radius = self._radii[start]
        near = numpy.sort(self._cells.within(self._middles[start], 2 * radius))
        radii = self._radii[near]
        near = self._middles[near[(radii > 0.7 * radius) & (radii < 1.4 * radius)]]
        place = near.mean(axis=0)
        return place, numpy.linalg.eigh(numpy.cov((near - place).T))[1][:, 2]

    def _walked(
        self, place: numpy.ndarray, way: numpy.ndarray, radius: float
    ) -> tuple[numpy.ndarray, bool]:
        place, way, most = as_doubles(place), as_doubles(way), _STEPS
        while True:
            steps, count = numpy.empty((most, 5)), ctypes.c_int()
            closed = LIBRARY.tubes_cloud_walk(
                self._cloud,
                address(place),
                address(way),
                ctypes.c_double(radius),
                most,
                address(steps),
                ctypes.byref(count),
            )
            steps = steps[: count.value].copy()
            if closed:
                return steps, True
            steps, closed = _once_round(steps, radius)
            if closed or len(steps) < most or most == _MOST_STEPS:
                return steps, closed
            most = min(most * _FURTHER, _MOST_STEPS)

    def _close(self, place: numpy.ndarray, reach: float) -> None:
        place = as_doubles(place)
        LIBRARY.tubes_cloud_close(self._cloud, address(place), ctypes.c_double(reach))


def _once_round(steps: numpy.ndarray, radius: float) -> tuple[numpy.ndarray, bool]:
    # A line that comes back onto itself is a ring, also when it missed the very place where it
    # began: one turn of it stays.
    if len(steps) <= _TURN:
        return steps, False
    places = steps[:, :3]
    ways = numpy.gradient(places, axis=0)
    ways /= numpy.linalg.norm(ways, axis=1)[:, None] + 1e-30
    for last in range(_TURN, len(steps)):
        before = slice(last - _TURN + 1)
        away = numpy.linalg.norm(places[before] - places[last], axis=1)
        again = numpy.flatnonzero((away < radius) & (ways[before] @ ways[last] > 0.8))
        if len(again):
            return steps[again[-1] : last], True
    return steps, False


def _with_tips(
    line: TubeLine, points: numpy.ndarray, normals: numpy.ndarray, walls: Cells
) -> TubeLine:
    if line.closed:
        return line
    first, last = (
        _tip(ahead, line.radius, points, normals, walls)
        for ahead in (line.points[::-1], line.points)
    )
    return TubeLine(line.points, line.radii, line.walls, line.closed, (first, last))


def _tip(
    line: numpy.ndarray,
    radius: float,
    points: numpy.ndarray,
    normals: numpy.ndarray,
    walls: Cells,
) -> numpy.ndarray | None:
    # Where the wall behind the last point of the line looks ahead and nothing lies past it.
    end = line[-1]
    way = end - line[max(0, len(line) - 4)]
    way /= numpy.linalg.norm(way) + 1e-30
    near = walls.within(end, 1.6 * radius)
    over = points[near] - end
    ahead = over @ way
    beside = numpy.linalg.norm(over - ahead[:, None] * way, axis=1)
    tip = (normals[near] @ way > 0.8) & (beside < 0.5 * radius) & (ahead > 0.3 * radius)
    if tip.sum() <= 5:
        return None
    far = numpy.median(ahead[tip])
    around = walls.within(end + way * far - way * 0.2 * radius, 2.5 * radius)
    behind = (points[around] - end) @ way < far + 0.35 * radius
    return end + way * far if behind.mean() > 0.97 else None
