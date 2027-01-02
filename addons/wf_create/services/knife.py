# Where a stroke on the screen cuts a mesh: the rings its outline leaves around what it goes right
# through, and of those the ones the stroke is seen to pass over with the walls behind them.
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy

from ..core.knife import cut_off
from ..core.pen import Place
from .knife_walls import Crossing, Uncut, through_the_walls
from .polylines import chains
from .surface_split import Sides, split

# In pixels: triangles with longer sides than this under the stroke are cut smaller first, because
# the cut is straight inside each of them.
_COARSE = 12.0
_ROUNDS = 12
# What is this close to the eye, or behind it, is not on the screen.
_NEAREST = 1e-6
# In pixels: the stroke passes over a ring where nothing else it cuts is in front of that for so
# long. Places of a ring that are farther apart are on different sides of where the outline starts.
_SEEN, _APART = 2, 100.0
# A corner of the mesh right on the stroke may be found on either side of it.
_ROUNDING = 1e-6


@dataclass(frozen=True)
class View:
    # From the space of the mesh to the one of the screen, and how many pixels that one has.
    to_screen: numpy.ndarray
    size: tuple[int, int]

    def places(self, points: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
        # In pixels, and how deep each point is as the screen shrinks it.
        seen = points @ self.to_screen[:3, :3].T + self.to_screen[:3, 3]
        depth = points @ self.to_screen[3, :3] + self.to_screen[3, 3]
        depth = numpy.where(depth > _NEAREST, depth, numpy.nan)
        return (seen[:, :2] / depth[:, None] + 1) / 2 * self.size, depth


@dataclass(frozen=True)
class Stroke:
    places: Sequence[Place]
    closed: bool


def cuts_of(
    points: numpy.ndarray, triangles: numpy.ndarray, view: View, stroke: Stroke
) -> list[list[Crossing]]:
    # For each wall that the stroke passes over the cut through it, and then those behind it.
    outline = numpy.array(cut_off(stroke.places, closed=stroke.closed))
    points, triangles = _fine_under(points, triangles, view, stroke)
    crossings, uncut = _crossings(points, triangles, view, outline)
    lengths, count = _lengths_of(outline), len(stroke.places)
    # One that stays open goes on past both ends, over what the user did not draw on.
    drawn = (0.0, lengths.sum()) if stroke.closed else (lengths[0], lengths[:count].sum())
    return through_the_walls(crossings, _passed(crossings, drawn), lengths.sum(), uncut)


def _passed(crossings: Sequence[Crossing], drawn: tuple[float, float]) -> list[int]:
    # The ones that are in front of all others somewhere between the two ends of the stroke.
    if not crossings:
        return []
    pixels = [_by_pixel(crossing.seen) for crossing in crossings]
    pixel, deep = numpy.concatenate(pixels, axis=1)
    number = numpy.repeat(numpy.arange(len(crossings)), [each.shape[1] for each in pixels])
    under = numpy.flatnonzero((drawn[0] <= pixel) & (pixel <= drawn[1]))
    under = under[numpy.lexsort((deep[under], pixel[under]))]
    first = numpy.diff(pixel[under], prepend=-1) > 0
    return numpy.flatnonzero(numpy.bincount(number[under[first]]) >= _SEEN).tolist()


def _by_pixel(seen: numpy.ndarray) -> numpy.ndarray:
    # How deep a ring is at every whole pixel along the outline that it goes over.
    ends = numpy.stack((seen[:-1], seen[1:]))
    start, end = numpy.where(ends[0, :, :1] > ends[1, :, :1], ends[::-1], ends)
    low, high = numpy.ceil(start[:, 0]), numpy.floor(end[:, 0])
    count = numpy.where(end[:, 0] - start[:, 0] < _APART, high - low + 1, 0).astype(int)
    row = numpy.repeat(numpy.arange(len(count)), count)
    pixel = low[row] + numpy.arange(len(row)) - numpy.repeat(numpy.cumsum(count) - count, count)
    share = (pixel - start[row, 0]) / numpy.maximum(end[row, 0] - start[row, 0], 1e-9)
    return numpy.stack((pixel, start[row, 1] + share * (end[row, 1] - start[row, 1])))


def _fine_under(
    points: numpy.ndarray, triangles: numpy.ndarray, view: View, stroke: Stroke
) -> tuple[numpy.ndarray, numpy.ndarray]:
    drawn = numpy.array(stroke.places)
    for _ in range(_ROUNDS):
        places, _ = view.places(points)
        corners = places[triangles]
        sides = numpy.linalg.norm(corners - numpy.roll(corners, -1, axis=1), axis=2)
        coarse = numpy.flatnonzero(sides.max(axis=1) > _COARSE)
        coarse = coarse[_reached(corners[coarse], drawn)]
        if not len(coarse):
            break
        named = Sides.named(triangles, len(points))
        cut = numpy.zeros(len(named.ends), dtype=bool)
        cut[named.of[coarse, sides[coarse].argmax(axis=1)]] = True
        points, triangles = split(points, triangles, named, cut)
    return points, triangles


def _reached(corners: numpy.ndarray, drawn: numpy.ndarray) -> numpy.ndarray:
    # Which triangles have a place of the stroke in the box around them.
    low, high = corners.min(axis=1) - 1, corners.max(axis=1) + 1
    near = (high >= drawn.min(axis=0)).all(axis=1) & (low <= drawn.max(axis=0)).all(axis=1)
    for number in numpy.flatnonzero(near).tolist():
        near[number] = ((drawn >= low[number]) & (drawn <= high[number])).all(axis=1).any()
    return near


def _crossings(
    points: numpy.ndarray, triangles: numpy.ndarray, view: View, outline: numpy.ndarray
) -> tuple[list[Crossing], Uncut]:
    places, depth = view.places(points)
    within = _inside(places, outline)
    mixed = within[triangles]
    crosses = mixed.any(axis=1) & ~mixed.all(axis=1)
    crosses &= numpy.isfinite(depth[triangles]).all(axis=1)
    uncut = Uncut(triangles, crosses, within)
    if not crosses.any():
        return [], uncut
    crossed = triangles[crosses]
    sides = Sides.named(crossed, len(points))
    first, second = sides.ends.T
    through = within[first] != within[second]
    share = _share_at(places[first[through]], places[second[through]], outline)
    near, far = depth[first[through]], depth[second[through]]
    share = share * near / (share * near + (1 - share) * far)
    found = numpy.zeros((len(first), 3))
    found[through] = points[first[through]] + share[:, None] * (
        points[second[through]] - points[first[through]]
    )
    links = _links(sides.of, within[crossed])
    ways = set(map(tuple, links.tolist()))
    lines = []
    for chain in chains(links):
        line = found[chain if _is_along(chain, ways) else chain[::-1]]
        seen, between = _seen(line, view, outline), tuple(sides.ends[chain[0]].tolist())
        lines.append(Crossing(line, chain[0] == chain[-1], seen=seen, between=between))
    return lines, uncut


def _links(sides: numpy.ndarray, within: numpy.ndarray) -> numpy.ndarray:
    # From one side of each triangle that the outline crosses to the other, with what is inside the
    # outline on the left.
    alone = within.sum(axis=1) == 1
    corner = numpy.where(alone, within.argmax(axis=1), within.argmin(axis=1))
    rows = numpy.arange(len(sides))
    after, before = sides[rows, corner], sides[rows, corner - 1]
    return numpy.where(
        alone[:, None], numpy.stack((after, before), axis=1), numpy.stack((before, after), axis=1)
    )


def _is_along(chain: list[int], ways: set[tuple[int, int]]) -> bool:
    return 2 * sum(step in ways for step in pairwise(chain)) >= len(chain) - 1


def _seen(line: numpy.ndarray, view: View, outline: numpy.ndarray) -> numpy.ndarray:
    # How far along the outline each place is, and how deep.
    places, shrunk = view.places(line)
    ways = numpy.roll(outline, -1, axis=0) - outline
    lengths = _lengths_of(outline)
    apart = places[:, None] - outline
    share = numpy.clip((apart * ways).sum(axis=2) / numpy.maximum(lengths, 1e-9) ** 2, 0, 1)
    side = numpy.linalg.norm(apart - share[..., None] * ways, axis=2).argmin(axis=1)
    rows = numpy.arange(len(places))
    along = (numpy.cumsum(lengths) - lengths)[side] + share[rows, side] * lengths[side]
    deep = (line @ view.to_screen[2, :3] + view.to_screen[2, 3]) / shrunk
    return numpy.stack((along, deep), axis=1)


def _lengths_of(outline: numpy.ndarray) -> numpy.ndarray:
    return numpy.linalg.norm(numpy.roll(outline, -1, axis=0) - outline, axis=1)


def _inside(places: numpy.ndarray, outline: numpy.ndarray) -> numpy.ndarray:
    # Whether a line to the right of each place meets the outline an odd number of times.
    order = numpy.argsort(places[:, 1])
    across, height = places[order].T
    within = numpy.zeros(len(places), dtype=bool)
    for start, end in _sides_of(outline):
        low, high = (start, end) if start[1] < end[1] else (end, start)
        first, last = numpy.searchsorted(height, (low[1], high[1]))
        part = slice(int(first), int(last))
        if first < last:
            slant = (high[0] - low[0]) / (high[1] - low[1])
            within[part] ^= across[part] < low[0] + (height[part] - low[1]) * slant
    found = numpy.empty_like(within)
    found[order] = within
    return found


def _sides_of(outline: numpy.ndarray) -> Iterator[tuple[numpy.ndarray, numpy.ndarray]]:
    return zip(outline, numpy.roll(outline, -1, axis=0), strict=True)


def _share_at(starts: numpy.ndarray, ends: numpy.ndarray, outline: numpy.ndarray) -> numpy.ndarray:
    # How far along each side on the screen it meets the outline, the middle one of an odd number.
    shares = numpy.full((len(starts), len(outline)), numpy.nan)
    ways = ends - starts
    for number, (corner, following) in enumerate(_sides_of(outline)):
        side = following - corner
        turned = ways[:, 0] * side[1] - ways[:, 1] * side[0]
        apart = corner - starts
        with numpy.errstate(divide="ignore", invalid="ignore"):
            along = (apart[:, 0] * side[1] - apart[:, 1] * side[0]) / turned
            across = (apart[:, 0] * ways[:, 1] - apart[:, 1] * ways[:, 0]) / turned
        met = (numpy.abs(numpy.stack((along, across)) - 0.5) <= 0.5 + _ROUNDING).all(axis=0)
        shares[met, number] = numpy.clip(along[met], 0, 1)
    missed = numpy.isnan(shares).all(axis=1)
    shares[missed, 0] = 0.5
    return numpy.nanmedian(shares, axis=1)
