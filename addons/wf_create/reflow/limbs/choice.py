# Between which two closed rows a limb is laid again, and with how many columns: where the most
# irregular vertices go for the fewest that are left, and where no line of the shape ends up aslant.
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy
from mathutils.bvhtree import BVHTree

from .closed_rows import FAR, NEAR, ClosedRow, Prices, RowSearch
from .crossings import LinePlaces
from .faces import Side
from .sleeve import Sleeve

# What an irregular vertex is worth where nobody looks, and how much more where everybody does,
# between these shares of all places.
_HIDDEN, _SHOWN, _DARKEST, _BRIGHTEST = 0.4, 1.1, 5, 90
# What a quad of way of a line costs when it is cut aslant, half of it when it runs along, and next
# to nothing when it runs round. As the sine of the way it goes: what is aslant and what is along.
_CUT, _CUT_ALONG, _CUT_ROUND = 0.6, 0.3, 0.02
_ASLANT, _STEEP = 0.3, 0.5
# In quads: a line this close to an edge belongs to it and not to the quad.
_ON_EDGE = 0.35
# Columns that much narrower than the others at the same place, in halvings, cost so much for each
# further one, up to so many. The others: within so many quads along, at so many places.
_NARROW, _NARROWER, _NARROWEST = 0.3, 1.3, 3
_SAME_PLACE, _PLACES = 1.5, 50
# Columns wider or narrower than a quad by more than this, and what each doubling costs.
_WIDEST, _NARROWEST_COLUMN, _SIZE = 1.45, 0.85, 4
# In quads: how far the rows of both sides may lie from the same place, what each one costs, how
# much must lie between the two ends and what each quad between them is worth.
_APART, _APART_COST, _LEAST_LENGTH, _LENGTH = 2.5, 0.4, 3, 0.02
# What each degree costs that the columns lean, and how many go unseen.
_LEAN, _LEAN_UNSEEN = 0.12, 6


@dataclass(frozen=True)
class Ends:
    gain: float
    columns: int
    # One row for each side.
    near: tuple[ClosedRow, ...]
    far: tuple[ClosedRow, ...]


@dataclass(frozen=True)
class Work:
    # What is known of a sleeve: how much of the world sees each vertex, which ones are irregular
    # and the lines that cross it.
    sleeve: Sleeve
    seen: numpy.ndarray
    irregular: numpy.ndarray
    lines: LinePlaces


def best_ends(works: Sequence[Work], counts: Sequence[int], quad: float) -> Ends | None:
    # works: a limb, or both of a pair, which get the same count.
    rows = [RowSearch(work.sleeve, quad).rows(counts, _prices(work, quad)) for work in works]
    best = None
    for count in counts:
        near, far = ([sides[end][count] for sides in rows] for end in (NEAR, FAR))
        fars = list(_on_both_sides(far))
        for first in _on_both_sides(near):
            for last in fars:
                pairs = list(zip(first, last, strict=True))
                if min(end.along - start.along for start, end in pairs) < _LEAST_LENGTH:
                    continue
                gain = _LENGTH * (last[0].along - first[0].along) + sum(
                    start.worth + end.worth - _size_cost(start, end, quad) for start, end in pairs
                )
                if best is not None and gain < best.gain:
                    continue
                leans = [_lean(start, end, quad) for start, end in pairs]
                gain -= _LEAN * sum(max(0, lean - _LEAN_UNSEEN) for lean in leans)
                if (best is None or gain > best.gain) and all(
                    start.sleeve.between(start.vertices, end.vertices) is not None
                    for start, end in pairs
                ):
                    best = Ends(gain, count, first, last)
    return best


def _on_both_sides(rows: Sequence[Sequence[ClosedRow]]) -> Iterator[tuple[ClosedRow, ...]]:
    # Each row, and for a pair of limbs the best one at the same place of the other.
    first, *others = rows
    for row in first:
        found = [row]
        for other in others:
            near = [twin for twin in other if abs(twin.along - row.along) < _APART]
            if near:
                found.append(
                    max(near, key=lambda t: t.worth - _APART_COST * abs(t.along - row.along))
                )
        if len(found) == len(rows):
            yield tuple(found)


def _size_cost(start: ClosedRow, end: ClosedRow, quad: float) -> float:
    sleeve = start.sleeve
    steps = (len(sleeve.girths) - 1) / sleeve.length
    girths = sleeve.girths[int(start.along * steps) : int(end.along * steps) + 1]
    width = girths / (len(start.vertices) * quad)
    off = numpy.log(numpy.maximum(width / _WIDEST, _NARROWEST_COLUMN / width))
    return _SIZE * numpy.mean(off.clip(0))


def _lean(start: ClosedRow, end: ClosedRow, quad: float) -> float:
    # How far the columns between two rows are from running along the limb, in degrees.
    count = len(start.vertices)
    (first, first_along), (last, last_along) = start.rising, end.rising
    even = numpy.arange(count) / count
    shift = round(((last - even).mean() - (first - even).mean()) * count)
    last, last_along = numpy.roll(last, shift), numpy.roll(last_along, shift)
    round_ = numpy.abs((last - first + 0.5) % 1 - 0.5)
    girth = float(numpy.median(start.sleeve.girths)) / quad
    along = numpy.maximum(1, last_along - first_along)
    return float(numpy.degrees(numpy.arctan2(round_ * girth, along)).mean())


def _prices(work: Work, quad: float) -> Prices:
    sleeve = work.sleeve
    dark, bright = numpy.percentile(work.seen, [_DARKEST, _BRIGHTEST])
    shown = numpy.clip((work.seen - dark) / (bright - dark + 1e-9), 0, 1)
    vertices = _HIDDEN + _SHOWN * shown
    # An irregular vertex goes when all quads round it do.
    valence = numpy.bincount(sleeve.quads.ravel(), minlength=len(vertices))
    shares = vertices * work.irregular / numpy.maximum(1, valence)
    quads = shares[sleeve.quads].sum(axis=1)
    quads, edges = _less_the_lines(work, quads, quad)
    narrow = numpy.log2(1 / numpy.maximum(_column_widths(sleeve, quad), 1e-6)) - _NARROWER
    quads = quads - _NARROW * numpy.clip(narrow, 0, _NARROWEST)
    return Prices(quads, vertices, work.irregular, edges)


def _less_the_lines(
    work: Work, worth: numpy.ndarray, quad: float
) -> tuple[numpy.ndarray, dict[Side, float]]:
    # A line of the shape makes the quads it lies in worth less. One on an edge costs both quads
    # beside it half, and a row along that edge gets it back.
    sleeve, lines, worth, edges = work.sleeve, work.lines, worth.copy(), {}
    tree = BVHTree.FromPolygons(sleeve.chart.points.tolist(), sleeve.quads.tolist())
    round_share = numpy.sqrt(numpy.maximum(0, 1 - lines.steepness**2))
    aslant = numpy.minimum(lines.steepness, round_share) > _ASLANT
    costs = lines.lengths * numpy.where(
        aslant, _CUT, numpy.where(lines.steepness > _STEEP, _CUT_ALONG, _CUT_ROUND)
    )
    for place, cost in zip(lines.points, costs.tolist(), strict=True):
        found = tree.find_nearest(place.tolist())[2]
        if found is None:
            continue
        side = _edge_beneath(sleeve, found, place, _ON_EDGE * quad)
        other = None if side is None else sleeve.faces.left.get(side[::-1])
        if side is None or other is None:
            worth[found] -= cost
            continue
        worth[found] -= cost / 2
        worth[other] -= cost / 2
        for way in (side, side[::-1]):
            edges[way] = edges.get(way, 0.0) + cost / 2
    return worth, edges


def _edge_beneath(sleeve: Sleeve, quad: int, place: numpy.ndarray, reach: float) -> Side | None:
    # The side of a quad that is the nearest to a place, when one is near enough.
    row = sleeve.quads[quad]
    start = sleeve.chart.points[row]
    ways = numpy.roll(start, -1, axis=0) - start
    share = ((place - start) * ways).sum(axis=1) / ((ways * ways).sum(axis=1) + 1e-30)
    foot = start + numpy.clip(share, 0, 1)[:, None] * ways
    away = numpy.linalg.norm(foot - place, axis=1)
    nearest = int(away.argmin())
    if away[nearest] >= reach:
        return None
    return int(row[nearest]), int(row[(nearest + 1) % 4])


def _column_widths(sleeve: Sleeve, quad: float) -> numpy.ndarray:
    # How wide the smooth field makes a column over each quad, against the ones at the same place.
    chart, along = sleeve.chart, sleeve.middles_along
    flat = chart.flat_corners()
    one, other = flat[:, 1] - flat[:, 0], flat[:, 2] - flat[:, 0]
    opened = 0.5 * numpy.abs(one[:, 0] * other[:, 1] - one[:, 1] * other[:, 0])
    corners = chart.points[chart.triangles]
    across = numpy.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    areas = 0.5 * numpy.linalg.norm(across, axis=1) / quad**2
    count = len(sleeve.quads)
    girth = numpy.interp(along, sleeve.girth_places, sleeve.girths) / quad
    width = (opened[:count] + opened[count:]) * girth / (areas[:count] + areas[count:] + 1e-12)
    places = numpy.linspace(0, sleeve.length, _PLACES)
    near = numpy.abs(along - places[:, None]) < _SAME_PLACE
    # Between long quads there are places without any.
    known = near.any(axis=1)
    usual = [numpy.median(width[quads]) for quads in near[known]]
    return width / numpy.interp(along, places[known], usual)
