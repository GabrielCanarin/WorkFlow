# Where a surface asks for small quads: hot where it bends the most, cold where it is flat or where
# nobody sees it. One level of the map for each height of relief, so moving the relief only blends
# levels that are ready. Works on a mesh one unit large.
from dataclasses import dataclass

import bpy
import numpy
from mathutils import Vector

from ..core.heat import RELIEF_HEIGHTS, asked_growth, level_shares
from .heat_paint import painted_heat
from .polylines import point_tree
from .surface_bends import surface_curvature
from .surface_flow import carried
from .surface_prep import reduced
from .surface_topology import Surface, neighbour_mean, unit, vertex_sum

_TRIANGLES = 120_000
# How far the surface softens, to tell its shape from the relief on it, and how wide a relief is.
_SOFTENING, _WIDTH = 0.035, 0.012
_BLUR, _MAX_ROUNDS = 0.015, 200
# A detail fades in over the last part of the height it needs.
_FADE = 0.25
# From cold to hot the bend grows this many times two, around the usual one of the mesh. Nothing
# flatter than a ball as large as the mesh counts as usual.
_DOUBLINGS, _FLATTEST = 3.2, 2.0

_VIEWERS, _LOWEST_VIEW = 48, -0.5
_SAMPLES, _NEAREST = 6_000, 10
# How far away the other wall of a thin sheet may be.
_WALL_REACH = 0.02
_LIFT, _GRAZING = 2e-3, 0.1
# Seen from less than the first share of the directions it is hidden, from the second it is not.
_HIDDEN, _SEEN = 0.06, 0.22


@dataclass(frozen=True)
class HeatMap:
    points: numpy.ndarray
    triangles: numpy.ndarray
    # A row for each point and a column for each height of relief, from 0 (cold) to 1 (hot).
    levels: numpy.ndarray


def heat_map(points: numpy.ndarray, triangles: numpy.ndarray, scene: bpy.types.Scene) -> HeatMap:
    surface = Surface.of(*reduced(points, triangles, _TRIANGLES, scene))
    facing = facing_of(surface)
    soft, height = _relief(surface, facing)
    sharp, plain = _bend(surface), _bend(soft)
    usual = max(_middle(sharp, surface), _FLATTEST)
    seen = _smooth_step((_visible(surface, facing) - _HIDDEN) / (_SEEN - _HIDDEN))
    levels = []
    for needed in RELIEF_HEIGHTS:
        kept = _smooth_step((height / needed - 1 + _FADE) / _FADE) if needed else 1.0
        bend = kept * sharp + (1 - kept) * numpy.minimum(sharp, plain)
        heat = 0.5 + numpy.log2(numpy.maximum(bend / usual, 1e-9)) / _DOUBLINGS
        levels.append(numpy.clip(heat, 0, 1) * seen)
    return HeatMap(surface.points, surface.triangles, numpy.stack(levels, axis=1))


def on_places(heat: HeatMap, places: numpy.ndarray, facing: numpy.ndarray) -> numpy.ndarray:
    # Cloth is thin: the wall that faces the same way counts, not the one that is hidden behind it.
    surface = Surface.of(heat.points, heat.triangles)
    return carried(places, surface, heat.levels, facing, _WALL_REACH)


def quad_sizes(
    levels: numpy.ndarray, detail: float, relief: float, paint: numpy.ndarray | None = None
) -> numpy.ndarray:
    # The side to ask for at each place, where the mean one is 1.
    heat = levels @ numpy.array(level_shares(relief))
    if paint is not None:
        heat = painted_heat(heat, paint)
    return numpy.exp(asked_growth(detail) * (0.5 - heat))


def facing_of(surface: Surface) -> numpy.ndarray:
    weighed = surface.normals * surface.areas[:, None]
    corners = surface.triangles.ravel()
    return unit(vertex_sum(len(surface.points), corners, numpy.repeat(weighed, 3, axis=0)))


def _edge(surface: Surface) -> float:
    # A small sheet softens into a point, without a length to measure.
    first, second = surface.points[surface.edges.pairs].transpose(1, 0, 2)
    return max(float(numpy.linalg.norm(first - second, axis=1).sum()) / max(len(first), 1), 1e-6)


def _blurred(values: numpy.ndarray, surface: Surface, reach: float) -> numpy.ndarray:
    # Each round spreads a value over half the square of an edge.
    rounds = min(int(2 * (reach / _edge(surface)) ** 2) + 1, _MAX_ROUNDS)
    columns = values.reshape(len(values), -1)
    for _ in range(rounds):
        columns = 0.5 * (columns + neighbour_mean(columns, surface.edges.pairs))
    return columns.reshape(values.shape)


def _bend(surface: Surface) -> numpy.ndarray:
    return _blurred(numpy.abs(surface_curvature(surface).bends).max(axis=1), surface, _BLUR)


def _middle(values: numpy.ndarray, surface: Surface) -> float:
    # The value with half of the area on each side.
    corners = surface.triangles.ravel()
    area = numpy.bincount(corners, numpy.repeat(surface.areas, 3), len(values))
    order = numpy.argsort(values)
    share = numpy.cumsum(area[order])
    return float(values[order][numpy.searchsorted(share, share[-1] / 2)])


def _relief(surface: Surface, facing: numpy.ndarray) -> tuple[Surface, numpy.ndarray]:
    # The surface without its relief, and how high the relief around each vertex is from its lowest
    # to its highest point. A single point says nothing: on the line of a corner it stands at zero.
    points = _blurred(surface.points, surface, _SOFTENING)
    above = ((surface.points - points) * unit(_blurred(facing, surface, _SOFTENING))).sum(axis=1)
    first, second = surface.edges.pairs.T
    low, high = above.copy(), above.copy()
    for _ in range(max(1, round(_WIDTH / _edge(surface)))):
        for reached, further in ((low, numpy.minimum), (high, numpy.maximum)):
            before = reached.copy()
            further.at(reached, first, before[second])
            further.at(reached, second, before[first])
    return surface.moved(points), _blurred(high - low, surface, _WIDTH / 2)


def _visible(surface: Surface, facing: numpy.ndarray) -> numpy.ndarray:
    # The share of the places someone could look from that see each vertex. Nobody looks from
    # right below. Measured on some vertices and spread to the ones that face the same way.
    points, tree = surface.points, surface.tree()
    step = numpy.arange(_VIEWERS) + 0.5
    up, turn = 1 - 2 * step / _VIEWERS, numpy.pi * (1 + 5**0.5) * step
    flat = numpy.sqrt(1 - up * up)
    ways = numpy.stack((numpy.cos(turn) * flat, numpy.sin(turn) * flat, up), axis=1)
    ways = ways[up > _LOWEST_VIEW]
    rays = [Vector(way) for way in ways]

    amount = min(_SAMPLES, len(points))
    chosen = numpy.random.default_rng(0).choice(len(points), amount, replace=False)
    ahead = facing[chosen] @ ways.T > _GRAZING
    seen = numpy.zeros(amount)
    for sample, place in enumerate((points[chosen] + _LIFT * facing[chosen]).tolist()):
        tried = numpy.flatnonzero(ahead[sample]).tolist()
        free = sum(tree.ray_cast(place, rays[way])[0] is None for way in tried)
        seen[sample] = free / max(len(tried), 1)

    samples = point_tree(points[chosen])
    count = min(_NEAREST, amount)
    near = numpy.array(
        [[index for _, index, _ in samples.find_n(place, count)] for place in points.tolist()]
    )
    alike = numpy.maximum((facing[chosen][near] * facing[:, None]).sum(axis=2), 0) + 1e-6
    return _blurred((seen[near] * alike).sum(axis=1) / alike.sum(axis=1), surface, _BLUR)


def _smooth_step(share: numpy.ndarray) -> numpy.ndarray:
    share = numpy.clip(share, 0, 1)
    return share * share * (3 - 2 * share)
