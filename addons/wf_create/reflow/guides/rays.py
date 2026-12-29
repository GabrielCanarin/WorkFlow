# Rays that run over a surface from one place to all sides, and how much the surface bends along
# them.
from dataclasses import dataclass

import numpy

from ..native import NearestPlaces
from ..vectors import unit

# How many rays, and in quads how far it is from one of their places to the next.
RAYS, STEP = 48, 0.25
# As a cosine: where the wall found turns more than this, the ray keeps the way the last one faced.
_TURNED_OVER = -0.2


@dataclass(frozen=True)
class Rays:
    # By ray and step: the places on the surface, the way it faces and the way the ray goes there.
    places: numpy.ndarray
    normals: numpy.ndarray
    ways: numpy.ndarray


def rays_from(
    walls: NearestPlaces, middle: numpy.ndarray, facing: numpy.ndarray, quad: float, reach: float
) -> Rays:
    # reach: in quads.
    side = [1.0, 0, 0] if abs(facing[0]) < 0.9 else [0, 1.0, 0]
    across = unit(numpy.cross(facing, side))
    turn = numpy.arange(RAYS) * 2 * numpy.pi / RAYS
    way = numpy.cos(turn)[:, None] * across + numpy.sin(turn)[:, None] * numpy.cross(facing, across)
    place, normal = numpy.tile(middle, (RAYS, 1)), numpy.tile(facing, (RAYS, 1))
    steps = [(place, normal, way)]
    for _ in range(int(reach / STEP)):
        place, faced, _, _ = walls(place + way * STEP * quad)
        turned_over = (faced * normal).sum(axis=1) < _TURNED_OVER
        normal = numpy.where(turned_over[:, None], normal, faced)
        way = unit(way - (way * normal).sum(axis=1)[:, None] * normal)
        steps.append((place, normal, way))
    return Rays(*(numpy.stack(each, axis=1) for each in zip(*steps, strict=True)))


def bends_along(rays: Rays, reach: int) -> numpy.ndarray:
    # In degrees, how much the surface turns up (above zero) or away along each ray, from so many
    # steps before each place to as many behind it.
    steps = numpy.arange(rays.normals.shape[1])
    before, after = numpy.maximum(steps - reach, 0), numpy.minimum(steps + reach, len(steps) - 1)
    sine = (unit(rays.normals[:, before]) * unit(rays.ways[:, after])).sum(axis=-1)
    bends = numpy.degrees(numpy.arcsin(numpy.clip(sine, -1, 1)))
    return bends * (2 * reach) / numpy.maximum(after - before, 1)


def cheapest_ring(prices: numpy.ndarray, inner: int, outer: int, slant: float) -> numpy.ndarray:
    # The step on every ray of the cheapest closed way round, which moves at most two steps in or
    # out from ray to ray and pays `slant` times the square of them. It starts between the two
    # steps given.
    rays, steps = prices.shape
    moves = numpy.array([-2, -1, 0, 1, 2])
    paid = slant * moves**2.0
    starts = numpy.arange(inner, outer)
    # By ray, start and step: what the way there costs and the step it came from.
    cost = numpy.full((rays, len(starts), steps), 1e9)
    came = numpy.zeros((rays, len(starts), steps), dtype=int)
    cost[0, numpy.arange(len(starts)), starts] = prices[0, starts]
    wide = numpy.full((len(starts), steps + 4), 1e9)
    for ray in range(1, rays):
        wide[:, 2:-2] = cost[ray - 1]
        choices = numpy.stack(
            [
                wide[:, 2 - move : 2 - move + steps] + price
                for move, price in zip(moves, paid, strict=True)
            ]
        )
        best = choices.argmin(axis=0)
        cost[ray] = numpy.take_along_axis(choices, best[None], axis=0)[0] + prices[ray]
        came[ray] = numpy.arange(steps) - moves[best]
    _, start, end = min(
        (cost[-1, index, start - move] + price, index, start - move)
        for index, start in enumerate(starts.tolist())
        for move, price in zip(moves.tolist(), paid.tolist(), strict=True)
        if 0 <= start - move < steps
    )
    ring = [end]
    for ray in range(rays - 1, 0, -1):
        ring.append(came[ray, start, ring[-1]])
    return numpy.array(ring[::-1])
