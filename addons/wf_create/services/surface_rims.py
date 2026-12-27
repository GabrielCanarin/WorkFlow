# The rims of a shape: the lines where a thin wall ends, such as a waistband, a hem or the opening
# of a helmet. Unlike the other corners, they are in the plan of the flow from the start.
from collections.abc import Sequence

import numpy
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from .polylines import Line, point_tree, resampled, smoothed, tangents
from .surface_chained import chained
from .surface_corners import bend_of, held, strong_corners
from .surface_drawn import beside_guides
from .surface_topology import Surface, unit

# In degrees: how much a corner bends that may be part of a rim.
_BEND = 60.0
# In quads: how far to each side the two walls are looked for, and the shortest rim that goes all
# the way around and that does not.
_ASIDE, _SHORTEST_RING, _SHORTEST = 2.0, 16.0, 30.0
# In degrees: how much the surface turns from one wall to the other, for a rim that goes all the way
# around and for one that does not. On the edge of a box it is 90.
_TURN_RING, _TURN = 95.0, 115.0
# How closely a rim is sampled, in quads, and how much its small waves are evened out.
_STEP, _BLUR = 0.5, 12
# Past this a longer corner is not a more important one.
_LONGEST = 40.0
# In quads: how far around a place its walls are looked at to find where they meet.
_AROUND, _ROUNDS, _RIDGE_BLUR = 1.5, 3, 2


def rims_of(shape: Surface, quad: float) -> list[Line]:
    walls = shape.tree()
    corners = held(strong_corners(shape, quad), walls, quad)
    return rims_among(corners, [bend_of(line, walls, quad) for line in corners], shape, quad)


def rims_among(
    corners: Sequence[Line], bends: Sequence[float], shape: Surface, quad: float
) -> list[Line]:
    # The longest first.
    worth = [
        bend * min(line.length / quad, _LONGEST) if bend > _BEND else 0.0
        for line, bend in zip(corners, bends, strict=True)
    ]
    walls, vertices = shape.tree(), point_tree(shape.points)
    order = sorted(range(len(corners)), key=lambda number: -worth[number])
    rims: list[Line] = []
    lines = chained([corners[number] for number in order if worth[number]], quad)
    for line in sorted(lines, key=lambda line: -line.length):
        length, turn = (_SHORTEST_RING, _TURN_RING) if line.closed else (_SHORTEST, _TURN)
        if line.length < length * quad:
            continue
        if _turn(line, shape.points, walls, vertices, quad) > turn:
            # A thick wall has two corners at its end, and one of them is enough.
            apart = beside_guides([smoothed(resampled(line, _STEP * quad), _BLUR)], rims, quad)
            rims += [rim for rim in apart if rim.length > length * quad]
    return rims


def on_the_ridge(rims: Sequence[Line], surface: Surface, quad: float) -> list[Line]:
    # The rims of a shape on another that is almost the same: each one right where its walls meet.
    if not rims:
        return []
    walls, vertices, reach = surface.tree(), point_tree(surface.points), _AROUND * quad
    found = list(rims)
    for number in range(len(found)):
        for _ in range(_ROUNDS):
            even = resampled(found[number], _STEP * quad)
            places = even.points.copy()
            for index, up in enumerate(_outwards(even, surface.points, vertices, reach)):
                # Past the ridge there is nothing: seen from there it is the first thing in the way.
                start = places[index] + reach * up
                hit = walls.ray_cast(start.tolist(), (-up).tolist(), 2 * reach)[0]
                if hit is not None:
                    places[index] = hit
            # An open line ends on the plane of a mirror, where rays go past the edge of the part:
            # its ends move like the places before them.
            ends = min(int(_AROUND / _STEP), len(places) // 2)
            if ends and not even.closed:
                shift = places - even.points
                places[:ends] = even.points[:ends] + shift[ends]
                places[-ends:] = even.points[-ends:] + shift[-ends - 1]
            found[number] = smoothed(Line(places, even.closed), _RIDGE_BLUR)
    return found


def _turn(
    line: Line, points: numpy.ndarray, walls: BVHTree, vertices: KDTree, quad: float
) -> float:
    # In degrees, from the wall on one side of the line to the one on the other.
    even = resampled(line, quad)
    turns = []
    for place, way, up in zip(
        even.points, tangents(even), _outwards(even, points, vertices, _AROUND * quad), strict=True
    ):
        aside = _ASIDE * quad * numpy.cross(up, way)
        left, right = (walls.find_nearest((place + side).tolist())[1] for side in (aside, -aside))
        turns.append(left.angle(right, 0.0))
    return float(numpy.degrees(numpy.median(turns)))


def _outwards(
    line: Line, points: numpy.ndarray, vertices: KDTree, reach: float
) -> list[numpy.ndarray]:
    # Away from the surface around each point of the line, and straight across the line.
    ways, found = tangents(line), []
    for place, way in zip(line.points, ways, strict=True):
        near = [vertex for _, vertex, _ in vertices.find_range(place.tolist(), reach)]
        up = place - points[near].mean(axis=0) if near else numpy.zeros(3)
        found.append(unit((up - (up @ way) * way)[None])[0])
    return found
