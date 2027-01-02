# The borders of a part where it was cut: which vertices of its quads lie along a cut, and the same
# number of them on both sides.
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy

from ...core.mirror import Plane
from ...services.polylines import Line, above_mirror, point_tree, reflected
from ...services.surface_gaps import border_loops
from ...services.surface_grid import Grid
from ..quad_mesh import QuadMesh
from ..rows.extra_row import way_across, with_row
from .columns import Way, closed, opened
from .drift import Stretch, changes
from .rail import Rail

# How many rows a column that opens or closes takes, the best first.
_DEPTHS = (3, 2, 1)
# What speaks against a place for one, beside how wide the quads are there: another one within this
# share of the border, and an irregular vertex within so many quads.
_BESIDE_ANOTHER, _ANOTHER_ROOM = 0.6, 0.25
_BESIDE_IRREGULAR, _IRREGULAR_ROOM = 0.4, 2.5
# And every quad it is away from where it is wanted, which is so many at most.
_AWAY, _AWAY_ROOM = 0.4, 6.0
# As a share of a quad: ends of cuts this close are one corner.
ONE_PLACE = 1e-3
# In quads: what is this close to the mirror has no other side, and what lies exactly on it.
_NEAR_MIRROR, _ON_MIRROR = 0.3, 1e-3
# In quads: a border vertex this far from the cut, between two closer than that, is where the
# engine left out a corner.
_LEFT_OUT, _CLOSE = 0.75, 0.5
# How many edges a vertex of an even border has.
_REGULAR = 3


@dataclass(frozen=True)
class Part:
    mesh: QuadMesh
    quad: float
    # Across which its sides are alike.
    mirror: Plane | None = None

    def crossed_by(self, line: Line) -> bool:
        return self.mirror is not None and crossing(line, self.mirror, self.quad)


def crossing(line: Line, mirror: Plane, quad: float) -> bool:
    above = line.points[:, mirror.axis] - mirror.place
    return bool(above.min() < -quad and above.max() > quad)


@dataclass
class _Search:
    # Where the next column opens or closes.
    part: Part
    line: Line
    taken: list[numpy.ndarray] = field(default_factory=list)


@dataclass(frozen=True)
class _Wish:
    wider: bool
    # Only on the mirror, or only away from it, where the cut crosses it. Which of them is tried
    # first.
    alone: tuple[bool | None, ...] = (None,)
    # By vertex of the border how many quads along the cut it is from where the column is wanted.
    away: Mapping[int, float] | None = None


def loop_along(mesh: QuadMesh, line: Line, *, other: bool = False) -> list[int]:
    # other: of a mesh that has both sides of the cut, the side farther from it.
    def away(loop: Sequence[int]) -> float:
        return float(point_tree(mesh.points[loop]).nearest(line.points)[1].mean())

    return sorted(border_loops(mesh.quads), key=away)[1 if other else 0]


def border_along(mesh: QuadMesh, line: Line, *, other: bool = False) -> list[int]:
    # Only as far as the cut goes.
    loop = loop_along(mesh, line, other=other)
    if line.closed:
        return loop
    places = point_tree(line.points)
    ends = point_tree(mesh.points[loop]).nearest(line.points[[0, -1]])[0].tolist()
    turned = loop[ends[0] :] + loop[: ends[0]]
    after = (ends[1] - ends[0]) % len(loop)
    return min(
        (turned[: after + 1], [turned[0], *turned[: after - 1 : -1]]),
        key=lambda way: float(places.nearest(mesh.points[way])[1].mean()),
    )


def image(line: Line, mirror: Plane) -> Line:
    return replace(line, points=reflected(line.points, mirror))


def without_notches(part: Part, line: Line) -> Part:
    # Where a border turns the engine may leave out the quad at the corner.
    part = _without_notches(part, line)
    if part.mirror is None or part.crossed_by(line):
        return part
    return _without_notches(part, image(line, part.mirror))


def _without_notches(part: Part, line: Line) -> Part:
    mesh, border = part.mesh, border_along(part.mesh, line)
    after = numpy.roll(mesh.quads, -1, axis=1)
    if ((mesh.quads == border[0]) & (after == border[1])).any():
        # A quad that goes there runs the other way round than those beside it.
        border.reverse()
    places, here = point_tree(line.points), mesh.points[border]
    away = places.nearest(here)[1] / part.quad
    near = away < _CLOSE
    grid = Grid.of(mesh.quads, len(mesh.points))
    inwards = (away > _LEFT_OUT) & numpy.roll(near, 1) & numpy.roll(near, -1)
    inwards &= grid.valence[border] > _REGULAR
    found = numpy.flatnonzero(inwards).tolist()
    if not found:
        return part
    count = len(mesh.points)
    added = [
        (border[at - 1], border[at], border[(at + 1) % len(border)], count + number)
        for number, at in enumerate(found)
    ]
    across = (numpy.roll(here, 1, axis=0) + numpy.roll(here, -1, axis=0) - here)[found]
    points = numpy.concatenate((mesh.points, line.points[places.nearest(across)[0]]))
    return replace(part, mesh=QuadMesh(points, numpy.concatenate((mesh.quads, added))))


def running_beside(part: Part, line: Line, beside: numpy.ndarray) -> Part:
    # With as many vertices along the cut as there are in `beside`, and every one of them close to
    # one of those.
    search, rail = _Search(part, line), Rail.of(line, part.quad)
    border = part.mesh.points[border_along(part.mesh, line)]
    stretch = _from_mirror_to_mirror(part, rail) if part.crossed_by(line) else None
    whole = stretch is None
    if whole and part.crossed_by(line):
        return with_count(part, line, len(beside))
    found = changes(
        rail.nearest(border),
        rail.nearest(beside),
        stretch or Stretch(0.0, rail.length),
        rail.length if line.closed else None,
    )
    for change in found:
        alone = None if whole else change.on_mirror
        border = border_along(search.part.mesh, line)
        along = rail.nearest(search.part.mesh.points[border])
        away = rail.between(along, change.along) / part.quad
        wish = _Wish(change.wider, (alone,), dict(zip(border, away.tolist(), strict=True)))
        search.part = _changed(search, wish) or search.part
    return with_count(search.part, line, len(beside))


def _from_mirror_to_mirror(part: Part, rail: Rail) -> Stretch | None:
    # The half of a cut that is on the side that is kept. None where it goes back and forth.
    above = above_mirror(rail.points, part.mirror) > 0
    steps = len(above) - 1
    over = numpy.flatnonzero(above[1:] != above[:-1]) + 1
    if len(over) != (2 if rail.closed else 1):
        return None
    if not rail.closed:
        at = float(over[0])
        ends = (0.0, at, False, True) if above[0] else (at, float(steps), True, False)
    elif above[over[0]]:
        ends = (float(over[0]), float(over[1]), True, True)
    else:
        ends = (float(over[1]), float(over[0] + steps), True, True)
    step = rail.length / steps
    return Stretch(ends[0] * step, ends[1] * step, *ends[2:])


def with_count(part: Part, line: Line, count: int) -> Part:
    # As near as it gets to so many vertices along the cut.
    missing = count - len(border_along(part.mesh, line))
    search = _Search(part, line)
    for _ in range(abs(missing) // 2):
        left = abs(count - len(border_along(search.part.mesh, line))) // 2
        if not left:
            break
        alone: tuple[bool | None, ...] = (None,)
        if part.crossed_by(line):
            # One more where the cut crosses the mirror is one on each side, unless it is on it.
            alone = (True,) if left == 1 else (False, True)
        made = _changed(search, _Wish(missing > 0, alone))
        if made is None:
            break
        search.part = made
    return search.part


def _changed(search: _Search, wish: _Wish) -> Part | None:
    part = search.part
    grid = Grid.of(part.mesh.quads, len(part.mesh.points))
    border = border_along(part.mesh, search.line)
    if not search.line.closed:
        # The corners stay, also when the vertices beside one go into it.
        border = border[1:-1] if wish.wider else border[2:-2]
    for depth in _DEPTHS:
        for alone in wish.alone:
            way = _best(search, grid, border, replace(wish, alone=(alone,)), depth)
            if way is None:
                continue
            mesh = _turned(part.mesh, grid, way, wider=wish.wider)
            place = part.mesh.points[way.vertices[0]]
            search.taken.append(place)
            if part.mirror is not None and not alone:
                there = reflected(place, part.mirror)
                search.taken.append(there)
                mesh = _on_the_other_side(mesh, there, depth, wider=wish.wider)
            if mesh is not None:
                return replace(part, mesh=mesh)
    return None


def _turned(mesh: QuadMesh, grid: Grid, way: Way, *, wider: bool) -> QuadMesh | None:
    return opened(mesh, way) if wider else closed(mesh, grid, way)


def _on_the_other_side(
    mesh: QuadMesh, place: numpy.ndarray, depth: int, *, wider: bool
) -> QuadMesh | None:
    grid = Grid.of(mesh.quads, len(mesh.points))
    border = numpy.flatnonzero(grid.border)
    nearest = border[numpy.linalg.norm(mesh.points[border] - place, axis=1).argmin()]
    way = Way.into(mesh, grid, int(nearest), depth)
    return None if way is None else _turned(mesh, grid, way, wider=wider)


def _best(
    search: _Search, grid: Grid, border: Sequence[int], wish: _Wish, depth: int
) -> Way | None:
    part, points, (alone,) = search.part, search.part.mesh.points, wish.alone
    irregular = points[numpy.flatnonzero((grid.extra != 0) & (grid.valence > 0))]
    sides = points[border] - points[numpy.roll(border, 1)]
    lengths = numpy.linalg.norm(sides, axis=1)
    wide = (lengths + numpy.roll(lengths, -1)) / 2 / part.quad
    around = len(border) * part.quad
    found, least = None, numpy.inf
    for at, vertex in enumerate(border):
        here = points[vertex]
        if alone is not None:
            away = abs(here[part.mirror.axis] - part.mirror.place) / part.quad
            if away > _ON_MIRROR if alone else away < _NEAR_MIRROR:
                continue
        price = -wide[at] if wish.wider else wide[at]
        if wish.away is not None:
            if wish.away[vertex] > _AWAY_ROOM:
                continue
            price += _AWAY * wish.away[vertex]
        way = Way.into(part.mesh, grid, vertex, depth)
        if way is None or not (wish.wider or closed(part.mesh, grid, way)):
            continue
        price += _BESIDE_ANOTHER * _close(search.taken, here[None], _ANOTHER_ROOM * around)
        ends = points[[way.vertices[0], way.vertices[-1]]]
        price += _BESIDE_IRREGULAR * _close(irregular, ends, _IRREGULAR_ROOM * part.quad)
        if price < least:
            found, least = way, price
    return found


def _close(others: Sequence[numpy.ndarray], places: numpy.ndarray, room: float) -> float:
    # From 0, for none within that room, to 1.
    if not len(others):
        return 0.0
    away = numpy.linalg.norm(numpy.array(others)[:, None] - places, axis=2).min()
    return max(0.0, 1 - float(away) / room)


def with_even_borders(part: Part, lines: Sequence[Line]) -> Part:
    # A row of quads from one odd border to another makes both of them even.
    for line in lines:
        border = loop_along(part.mesh, line)
        if len(border) % 2 == 0:
            continue
        if part.mirror is not None:
            part = _with_row_over_the_mirror(part, border)
            continue
        others = [
            loop
            for loop in border_loops(part.mesh.quads)
            if len(loop) % 2 and set(loop) != set(border)
        ]
        cuts = [set(loop_along(part.mesh, other)) for other in lines]
        # Another cut before a border that is not one.
        first = [loop for loop in others if set(loop) in cuts] or others
        if first:
            goal = min(first, key=lambda loop: _apart(part.mesh.points, border, loop))
            part = _with_row(part, border, goal) or part
    return part


def _apart(points: numpy.ndarray, first: Sequence[int], second: Sequence[int]) -> float:
    return float(numpy.linalg.norm(points[first].mean(axis=0) - points[second].mean(axis=0)))


def _with_row(part: Part, first: list[int], second: list[int]) -> Part | None:
    mesh = part.mesh
    inside = ~Grid.of(mesh.quads, len(mesh.points)).border
    inside[first] = inside[second] = True
    way = way_across(mesh, first, second, inside)
    made = None if way is None else with_row(mesh, way)
    return None if made is None else replace(part, mesh=made[0])


def _with_row_over_the_mirror(part: Part, border: list[int]) -> Part:
    mesh, mirror = part.mesh, part.mirror
    grid = Grid.of(mesh.quads, len(mesh.points))
    away = numpy.abs(mesh.points[:, mirror.axis] - mirror.place) / part.quad
    middle = numpy.flatnonzero((away < _ON_MIRROR) & ~grid.border & (grid.valence > 0))
    inside = ~grid.border
    inside[border] = True
    half = way_across(mesh, border, middle.tolist(), inside)
    if half is None:
        return part
    there = point_tree(mesh.points).nearest(reflected(mesh.points[half], mirror))[0].tolist()
    way = half + there[-2::-1]
    # From a vertex on the mirror it goes there and back.
    made = with_row(mesh, way) if len(set(way)) == len(way) else None
    return part if made is None else replace(part, mesh=made[0])
