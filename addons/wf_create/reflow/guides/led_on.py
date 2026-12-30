# Strong lines led on along the weaker corners they end on, as far as no other strong line is near.
import numpy

from ...services.polylines import Line, point_tree
from .strength import within

# How many times all lines are led on.
_ROUNDS = 2
# In quads: how near another line is that stops one, how far from its end a weaker corner may be and
# what of the line tells which way it runs.
_NEAR, _REACH, _END = 1.0, 1.2, 2.5
# A little more than what counts, for a search that rounds.
_SPARE = 1.01
# As a cosine: how well the way on has to follow the line, over so many points.
_AHEAD, _LOOK = 0.8, 8
_FEWEST_POINTS = 4
# In quads: how far in front of the end the way on starts, and how long it is at least.
_IN_FRONT, _LEAST = 0.3, 1.0


def led_on(lines: list[Line], weaker: list[Line], quad: float) -> list[Line]:
    if len(lines) < 2:
        return lines
    paths = _Paths(lines, weaker, quad)
    lines = list(lines)
    for _ in range(_ROUNDS):
        for number, line in enumerate(lines):
            if line.closed:
                continue
            points = paths.led_on(line.points, number)
            points = paths.led_on(points[::-1], number)[::-1]
            if len(points) > len(line.points):
                lines[number] = Line(points)
                paths.grown(number, points)
    return lines


class _Paths:
    # The weaker corners, and which of the lines is near each of their points.
    def __init__(self, lines: list[Line], weaker: list[Line], quad: float) -> None:
        self._quad = quad
        self._points = numpy.concatenate([line.points for line in weaker])
        ends = numpy.cumsum([len(line.points) for line in weaker])
        path = numpy.repeat(numpy.arange(len(weaker)), numpy.diff(ends, prepend=0))
        self._first, self._behind = numpy.concatenate(([0], ends))[path], ends[path]
        self._tree = point_tree(self._points)
        self._near = numpy.zeros((len(lines), len(self._points)), dtype=bool)
        all_points = numpy.concatenate([line.points for line in lines])
        line_of = numpy.repeat(numpy.arange(len(lines)), [len(line.points) for line in lines])
        place, point, away = within(point_tree(all_points), self._points, _SPARE * _NEAR * quad)
        near = away < _NEAR * quad
        self._near[line_of[point[near]], place[near]] = True
        self._lines_near = self._near.sum(axis=0)

    def grown(self, number: int, points: numpy.ndarray) -> None:
        near = point_tree(points).nearest(self._points)[1] < _NEAR * self._quad
        self._lines_near += near & ~self._near[number]
        self._near[number] |= near

    def led_on(self, line: numpy.ndarray, number: int) -> numpy.ndarray:
        # The line with the longest way on from its end.
        quad, end = self._quad, line[-1]
        step = numpy.linalg.norm(numpy.diff(line, axis=0), axis=1).mean()
        ahead = end - line[-1 - min(len(line) - 1, round(_END * quad / step))]
        ahead /= numpy.linalg.norm(ahead)
        taken = self._lines_near > self._near[number]
        longest, best = _LEAST * quad, None
        for _, at, _ in self._tree.find_range(end, _REACH * quad):
            onward = slice(at, self._behind[at]), slice(self._first[at], at + 1)
            for way, turned in zip(onward, (1, -1), strict=True):
                points, stops = self._points[way][::turned], taken[way][::turned]
                first = self._in_front(points, end, ahead)
                if first is None:
                    continue
                points, stops = points[first:], stops[first:]
                if stops.any():
                    points = points[: stops.argmax()]
                if len(points) * step > longest:
                    longest, best = len(points) * step, points
        return line if best is None else numpy.concatenate((line, best))

    def _in_front(
        self, points: numpy.ndarray, end: numpy.ndarray, ahead: numpy.ndarray
    ) -> int | None:
        # The first of the points in front of the end, when they run the same way.
        if len(points) < _FEWEST_POINTS:
            return None
        way = points[min(_LOOK, len(points) - 1)] - points[0]
        way /= numpy.linalg.norm(way) + 1e-12
        in_front = (points - end) @ ahead > _IN_FRONT * self._quad
        return int(in_front.argmax()) if way @ ahead >= _AHEAD and in_front.any() else None
