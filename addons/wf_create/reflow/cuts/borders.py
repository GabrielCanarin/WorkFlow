# The borders of a part where it was cut: which vertices of its quads lie along a cut, and the same
# number of them on both sides.
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy

from ...core.mirror import Plane
from ...services.polylines import Line, point_tree, reflected
from ...services.surface_gaps import border_loops
from ...services.surface_grid import Grid
from ..quad_mesh import QuadMesh
from ..rows.extra_row import way_across, with_row
from .columns import Way, closed, opened

# How many rows a column that opens or closes takes, the best first.
_DEPTHS = (3, 2, 1)
# What speaks against a place for one, beside how wide the quads are there: another one within this
# share of the border, and an irregular vertex within so many quads.
_BESIDE_ANOTHER, _ANOTHER_ROOM = 0.6, 0.25
_BESIDE_IRREGULAR, _IRREGULAR_ROOM = 0.4, 2.5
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
    wider: bool
    taken: list[numpy.ndarray] = field(default_factory=list)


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


def without_notches(part: Part, line: Line) -> Part:
    # Where a border turns the engine may leave out the quad at the corner.
    mesh, border = part.mesh, border_along(part.mesh, line)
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


def with_count(part: Part, line: Line, count: int) -> Part:
    # As near as it gets to so many vertices along the cut.
    missing = count - len(border_along(part.mesh, line))
    search = _Search(part, wider=missing > 0)
    for _ in range(abs(missing) // 2):
        left = abs(count - len(border_along(search.part.mesh, line))) // 2
        if not left:
            break
        made = _changed(search, line, left)
        if made is None:
            break
        search.part = made
    return search.part


def _changed(search: _Search, line: Line, left: int) -> Part | None:
    part, crossed = search.part, search.part.crossed_by(line)
    grid = Grid.of(part.mesh.quads, len(part.mesh.points))
    border = border_along(part.mesh, line)
    if not line.closed:
        # The corners stay, also when the vertices beside one go into it.
        border = border[1:-1] if search.wider else border[2:-2]
    # One more where the cut crosses the mirror is one on each side, unless it is on the mirror.
    tries = [
        (depth, alone) for depth in _DEPTHS for alone in ((False, True) if crossed else (False,))
    ]
    if crossed and left == 1:
        tries = [(depth, True) for depth in _DEPTHS]
    for depth, alone in tries:
        way = _best(search, grid, border, depth, alone=alone if crossed else None)
        if way is None:
            continue
        mesh = _turned(part.mesh, grid, way, wider=search.wider)
        place = part.mesh.points[way.vertices[0]]
        search.taken.append(place)
        if part.mirror is not None and not alone:
            there = reflected(place, part.mirror)
            search.taken.append(there)
            mesh = _on_the_other_side(mesh, there, depth, wider=search.wider)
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
    search: _Search, grid: Grid, border: Sequence[int], depth: int, *, alone: bool | None
) -> Way | None:
    # alone: only on the mirror, or only away from it, where the cut crosses it.
    part, points = search.part, search.part.mesh.points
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
        way = Way.into(part.mesh, grid, vertex, depth)
        if way is None or not (search.wider or closed(part.mesh, grid, way)):
            continue
        price = -wide[at] if search.wider else wide[at]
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
    made = with_row(mesh, half + there[-2::-1])
    return part if made is None else replace(part, mesh=made[0])
