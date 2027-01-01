# Where a stroke on the screen cuts a mesh: the rings its outline leaves around what it goes right
# through, and of those only the ones the stroke was seen to pass over.
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy

from ..core.knife import cut_off
from ..core.pen import Place
from .polylines import Line, point_tree, walked
from .surface_split import Sides, split

# In pixels: triangles with longer sides than this under the stroke are cut smaller first, because
# the cut is straight inside each of them.
_COARSE = 12.0
_ROUNDS = 12
# What is this close to the eye, or behind it, is not on the screen.
_NEAREST = 1e-6
# The stroke passes over a ring when it does so for this many places.
_SEEN = 3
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
    # Where on the mesh it passes, in the space of the mesh, and how near is the same place there.
    seen: numpy.ndarray
    reach: float


def cuts_of(
    points: numpy.ndarray, triangles: numpy.ndarray, view: View, stroke: Stroke
) -> list[Line]:
    outline = numpy.array(cut_off(stroke.places, closed=stroke.closed))
    points, triangles = _fine_under(points, triangles, view, stroke)
    return [
        line
        for line in _crossings(points, triangles, view, outline)
        if (point_tree(line.points).nearest(stroke.seen)[1] <= stroke.reach).sum() >= _SEEN
    ]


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
) -> list[Line]:
    places, depth = view.places(points)
    within = _inside(places, outline)
    mixed = within[triangles]
    crossed = triangles[(mixed.any(axis=1) & ~mixed.all(axis=1))]
    crossed = crossed[numpy.isfinite(depth[crossed]).all(axis=1)]
    if not len(crossed):
        return []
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
    return walked(found, sides.of[through[sides.of]].reshape(-1, 2))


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
