# The creases and corners of a surface as lines: where it bends the most across them, joined over
# short gaps. Lengths are in quads, so the same shape gives the same lines at any size.
from collections.abc import Sequence
from dataclasses import dataclass

import numpy
from mathutils.kdtree import KDTree

from .polylines import Line, point_tree, resampled, smoothed, tangents
from .surface_bends import Curvature
from .surface_paths import Roads, cheapest_path
from .surface_topology import (
    Surface,
    connected_labels,
    cross,
    half_edges,
    neighbour_lists,
    unit,
    vertex_sum,
)

# A line starts where the surface turns this much (radians) per quad, and has a clear stretch.
_WEAK_BEND, _CLEAR_BEND = 0.3, 0.35
_CLEAR_SHARE = 0.4
_TIE_BREAKER = 1e-6 * numpy.array((0.61, 0.53, 0.59))
_MIN_PIECE = 5.0
_PIECE_BLUR = 6
_LINE_BLUR = 4
# Two ends this close are one line that the detail interrupted; a ring may miss a longer stretch.
_GAP = 8.0
_RING_GAP_SHARE, _MAX_RING_GAP = 0.12, 25.0
_MIN_FACING, _MIN_FACING_NEAR = 0.35, -0.3
_BRIDGE_VISITS = 4_000
_BRIDGE_BEND = 0.4
_LONGEST_BRIDGE = 1.6
# Between lines closer than this the engine finds no way across. The row of quads beside the line
# that stays falls on the other corner anyway.
_APART = 1.4
# A line pointing at the seam by more than this (the cosine) crosses it instead of running beside.
_ALONG_SEAM = 0.7
_MIN_RING, _MIN_OPEN = 6.0, 5.0
# A crease stands out from what is this far around it, or bends more than any grain does.
_AROUND, _SPARSE = 4.0, 4
_ALONE, _OVER_AROUND, _BEYOND_GRAIN = 0.35, 2.3, 2.3
# A ring that keeps at least this share of its way clear of other lines stays closed.
_WHOLE_RING = 0.97


@dataclass(frozen=True)
class _Grid:
    points: numpy.ndarray
    neighbours: list[list[int]]
    nearest: KDTree


def crease_lines(
    surface: Surface,
    curvature: Curvature,
    quad: float,
    seam: numpy.ndarray | None = None,
    *,
    bar: float = 1.0,
) -> list[Line]:
    # The most important first. No two run side by side with less than a quad between them, nor
    # beside the seam of a mirror, whose vertices are given: it is a line of its own. With a `bar`
    # of 2 the surface has to bend twice as much.
    points = surface.points
    beside = point_tree(points[seam]) if seam is not None and len(seam) else None
    grid = _Grid(points, neighbour_lists(len(points), surface.edges.pairs), point_tree(points))
    found = []
    for side in (1, -1):
        bend = side * curvature.bends[:, 2 if side > 0 else 0] * quad / bar
        direction = curvature.directions[:, :, 2 if side > 0 else 0]
        pieces = _crests(surface, bend, direction, quad)
        found += _joined(grid, pieces, bend, quad)
    strongest = numpy.maximum(curvature.bends[:, 2], -curvature.bends[:, 0]) * quad / bar
    found = [part for line in found for part in _off_the_seam(line, beside, quad)]
    return _spaced_out(found, grid.nearest, strongest, quad)


def _off_the_seam(line: Line, seam: KDTree | None, quad: float) -> list[Line]:
    if seam is None:
        return [line]
    even = resampled(line, quad / 3)
    near = [seam.find(place) for place in even.points.tolist()]
    close = numpy.array([distance for *_, distance in near]) < _APART * quad
    across = unit(numpy.array([place[:] for place, *_ in near]) - even.points)
    running = numpy.abs((across * tangents(even)).sum(axis=1)) < _ALONG_SEAM
    free = ~(close & running)
    if free.all():
        return [line]
    return [Line(even.points[run]) for run in _runs(free) if run.stop - run.start > 1]


def _crests(
    surface: Surface, bend: numpy.ndarray, direction: numpy.ndarray, quad: float
) -> list[Line]:
    # A crest crosses an edge where the bend stops growing along its own direction.
    points, triangles = surface.points, surface.triangles
    slope = numpy.zeros((len(triangles), 3))
    for corner in range(3):
        opposite = points[triangles[:, (corner + 2) % 3]] - points[triangles[:, (corner + 1) % 3]]
        slope += cross(surface.normals, opposite) * bend[triangles[:, corner], None]
    corners = triangles.ravel()
    slope = vertex_sum(len(points), corners, numpy.repeat(slope / 2, 3, axis=0))
    # On a clean shape the crest falls exactly on the vertices, where the growth has no sign.
    slope += _TIE_BREAKER * numpy.abs(slope).max()
    growth = (slope * direction).sum(axis=1)

    # One number for both ends sorts many times faster than the pair.
    ends = numpy.sort(half_edges(triangles), axis=1).astype(numpy.int64)
    pairs, edge_of = numpy.unique(ends[:, 0] * len(points) + ends[:, 1], return_inverse=True)
    first, second = numpy.divmod(pairs, len(points))
    same_way = numpy.where((direction[first] * direction[second]).sum(axis=1) < 0, -1, 1)
    here, there = growth[first], growth[second] * same_way
    step = points[second] - points[first]
    peak = here * (step * direction[first]).sum(axis=1) > 0
    peak |= -there * (step * direction[second] * same_way[:, None]).sum(axis=1) > 0
    share = numpy.abs(here) / (numpy.abs(here) + numpy.abs(there) + 1e-30)
    strength = (1 - share) * bend[first] + share * bend[second]
    crossed = (here * there < 0) & peak & (numpy.minimum(bend[first], bend[second]) > 0)
    crossed &= strength > _WEAK_BEND
    places = points[first] * (1 - share)[:, None] + points[second] * share[:, None]

    edge_of = edge_of.reshape(-1, 3)
    through = crossed[edge_of]
    passing = through.sum(axis=1) == 2
    links = edge_of[passing][through[passing]].reshape(-1, 2)
    lengths = numpy.linalg.norm(places[links[:, 0]] - places[links[:, 1]], axis=1)
    piece = connected_labels(len(pairs), links[:, 0], links[:, 1])[links[:, 0]]
    total = numpy.bincount(piece, lengths, len(pairs))[piece]
    clear = lengths * (strength[links].mean(axis=1) > _CLEAR_BEND)
    clear = numpy.bincount(piece, clear, len(pairs))[piece]
    kept = links[(total >= _MIN_PIECE * quad) & (clear >= _CLEAR_SHARE * total)]
    return [smoothed(line, _PIECE_BLUR) for line in _walked(places, kept)]


def _walked(places: numpy.ndarray, links: numpy.ndarray) -> list[Line]:
    around: dict[int, list[int]] = {}
    for one, other in links.tolist():
        around.setdefault(one, []).append(other)
        around.setdefault(other, []).append(one)
    used: set[tuple[int, int]] = set()
    lines = []
    # Ends and forks first, so that only rings are left to start in the middle.
    for start in sorted(around, key=lambda place: len(around[place]) == 2):
        for following in around[start]:
            if (min(start, following), max(start, following)) in used:
                continue
            chain, before, here = [start], start, following
            while True:
                used.add((min(before, here), max(before, here)))
                chain.append(here)
                if len(around[here]) != 2 or here == start:
                    break
                one, other = around[here]
                before, here = here, other if one == before else one
                if (min(before, here), max(before, here)) in used:
                    break
            lines.append(Line(places[chain], chain[0] == chain[-1]))
    return lines


def _joined(grid: _Grid, pieces: list[Line], bend: numpy.ndarray, quad: float) -> list[Line]:
    # The bridge over a gap follows the strongest bend left there.
    costs = (1 + 3 * numpy.exp(-numpy.maximum(bend, 0) / _BRIDGE_BEND)).tolist()
    roads = Roads(grid.points.tolist(), grid.neighbours)
    rings = [line for line in pieces if line.closed]
    open_lines = [line for line in pieces if not line.closed]
    while open_lines:
        used: set[int] = set()
        created = []
        for (one, one_end), (other, other_end) in _facing_ends(open_lines, quad):
            if one in used or other in used:
                continue
            first, second = open_lines[one].points, open_lines[other].points
            first = first if one_end else first[::-1]
            second = second[::-1] if other_end else second
            start, goal = (grid.nearest.find(place)[1] for place in (first[-1], second[0]))
            path = cheapest_path(roads, start, goal, costs, _BRIDGE_VISITS)
            if path is None:
                continue
            bridge = Line(grid.points[path])
            straight = max(float(numpy.linalg.norm(first[-1] - second[0])), quad)
            if bridge.length > _LONGEST_BRIDGE * straight:
                continue
            used |= {one, other}
            if one == other:
                rings.append(
                    Line(numpy.concatenate((first, grid.points[path[1:-1]], first[:1])), True)
                )
            else:
                created.append(Line(numpy.concatenate((first, grid.points[path[1:-1]], second))))
        if not used:
            break
        open_lines = [line for index, line in enumerate(open_lines) if index not in used] + created
    return rings + open_lines


def _facing_ends(lines: list[Line], quad: float) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    # Pairs of ends that point at each other, the best match first: (line, 0 start or 1 end).
    names, places, outward = [], [], []
    for index, line in enumerate(lines):
        even = resampled(line, quad / 2).points
        reach = min(4, len(even) - 1)
        for end, (tip, inside) in enumerate(((0, reach), (-1, -1 - reach))):
            names.append((index, end))
            places.append(even[tip])
            outward.append(even[tip] - even[inside])
    away = unit(numpy.array(outward))
    tree = point_tree(numpy.array(places))
    matches = []
    for one, place in enumerate(places):
        for _, other, distance in tree.find_range(place, _MAX_RING_GAP * quad):
            if other <= one:
                continue
            limit = _GAP * quad
            if names[one][0] == names[other][0]:
                length = lines[names[one][0]].length
                if length < _GAP * quad:
                    continue
                limit = max(limit, min(_RING_GAP_SHARE * length, _MAX_RING_GAP * quad))
            if distance > limit:
                continue
            between = (places[other] - place) / max(distance, 1e-20)
            facing = away[one] @ between, -(away[other] @ between)
            needed = _MIN_FACING if distance > quad else _MIN_FACING_NEAR
            if min(facing) >= needed or distance < 1e-9 * quad:
                matches.append((distance * (5 - 2 * sum(facing)), one, other))
    return [(names[one], names[other]) for _, one, other in sorted(matches)]


def _spaced_out(
    lines: Sequence[Line], vertices: KDTree, bend: numpy.ndarray, quad: float
) -> list[Line]:
    ranked = []
    for line in lines:
        even = smoothed(resampled(line, quad / 3), _LINE_BLUR)
        nearest = (vertices.find_n(place, 4) for place in even.points.tolist())
        bends = numpy.array([max(bend[index] for _, index, _ in found) for found in nearest])
        bends /= min(
            _ALONE + _OVER_AROUND * _bend_around(even, vertices, bend, quad), _BEYOND_GRAIN
        )
        weight = float(numpy.median(bends)) * min(line.length / quad, 40)
        ranked.append((weight * (1.5 if line.closed else 1), even, bends))
    ranked.sort(key=lambda entry: -entry[0])

    kept: list[Line] = []
    for _, whole, bends in ranked:
        kept += [
            line
            for line, bent in _with_room(whole, bends, kept, quad)
            if len(line.points) >= 4
            and line.length >= (_MIN_RING if line.closed else _MIN_OPEN) * quad
            and numpy.median(bent) >= 1
        ]
    return kept


def _bend_around(line: Line, vertices: KDTree, bend: numpy.ndarray, quad: float) -> float:
    around = [
        numpy.median(bend[[index for _, index, _ in vertices.find_range(place, _AROUND * quad)]])
        for place in line.points[::_SPARSE].tolist()
    ]
    return float(numpy.median(around))


def _with_room(
    line: Line, bends: numpy.ndarray, others: list[Line], quad: float
) -> list[tuple[Line, numpy.ndarray]]:
    # The stretches of the line that run away from the others, and how much they bend.
    if not others:
        return [(line, bends)]
    taken = point_tree(numpy.concatenate([other.points for other in others]))
    gaps = [taken.find(place)[2] for place in line.points.tolist()]
    free, points = numpy.array(gaps) > _APART * quad, line.points
    if free.all() or (line.closed and free.mean() >= _WHOLE_RING):
        return [(line, bends)]
    if line.closed:
        # Starting at a gap, no stretch is cut in two.
        start = -int(numpy.argmin(free[:-1]))
        points, bends, free = (
            numpy.roll(values[:-1], start, axis=0) for values in (points, bends, free)
        )
    return [(Line(points[run]), bends[run]) for run in _runs(free)]


def _runs(chosen: numpy.ndarray) -> list[slice]:
    changes = numpy.flatnonzero(numpy.diff(numpy.concatenate(([0], chosen.astype(int), [0]))))
    return [slice(*run) for run in changes.reshape(-1, 2).tolist()]
