# Parts of a shape that turn round an axis, read from its surface alone: a line that turns, how far
# the middle strays from the axis along it, and where round the circle the surface really is.
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from typing import NamedTuple, Self

import numpy

from ...services.native import NearestSearch
from ...services.polylines import Line, lengths_along
from ...services.surface_topology import Walls, triangle_tree
from ..vectors import soft_unit
from .axes import Axis, Facets, axis_of
from .centre_line import evenly_spaced
from .profile_places import ProfilePlaces

# The angles round an axis at which a shape is cut.
TURNS = numpy.arange(48) * 2 * numpy.pi / 48
# In quads, from one place of a profile to the next.
_STEP = 0.25
# Triangles drawn to look for an axis, and the least share of the area that is worth another axis
# and that one has to explain.
_DRAWN, _LEAST_LEFT, _LEAST_EXPLAINED = 6000, 0.03, 0.01
# In quads: the shortest chain that counts, and for how much of a chain the others must agree.
_SHORTEST, _LEAST_AGREED = 4.0, 5.0
# In quads, how far the surface may be from the line that turns.
_THERE = 0.45


@dataclass(frozen=True)
class Profile:
    axis: Axis
    # By place: how far from the axis and how high, the way the surface looks there, and how far the
    # middle is from the axis along its two ways across.
    points: numpy.ndarray
    ways: numpy.ndarray
    middles: numpy.ndarray
    # By place and turn, whether the surface is there.
    there: numpy.ndarray
    # From place to place.
    step: float
    # Whether the first and the last place lie on the axis and close the body.
    capped: tuple[bool, bool] = (False, False)

    def __len__(self) -> int:
        return len(self.points)

    @cached_property
    def places(self) -> ProfilePlaces:
        return ProfilePlaces(self.points, self.ways, self.step / _STEP)

    def part(self, start: int, end: int) -> Self:
        kept = slice(start, end)
        capped = self.capped[0] and start == 0, self.capped[1] and end == len(self)
        arrays = (each[kept] for each in (self.points, self.ways, self.middles, self.there))
        return replace(self, **dict(zip(_BY_PLACE, arrays, strict=True)), capped=capped)

    def placed(
        self, points: numpy.ndarray, normals: numpy.ndarray, reach: float, facing: float = 0.7
    ) -> "Placed":
        # Where points of a surface lie. The second time round, from the middle of the place that
        # was found.
        axis = self.axis
        x, y, height = axis.reckoned(points)
        turned = normals @ axis.first, normals @ axis.second, normals @ axis.way
        middles, chosen = numpy.zeros((len(points), 2)), numpy.arange(len(points))
        for _ in range(2):
            over, beside = x[chosen] - middles[chosen, 0], y[chosen] - middles[chosen, 1]
            away = numpy.hypot(over, beside) + 1e-12
            outwards = (turned[0][chosen] * over + turned[1][chosen] * beside) / away
            index, distance = self.places.nearest(
                numpy.stack((away, height[chosen]), axis=1),
                numpy.stack((outwards, turned[2][chosen]), axis=1),
                reach,
                facing,
            )
            found = index >= 0
            chosen, index, distance = chosen[found], index[found], distance[found]
            middles[chosen] = self.middles[index]
        places = numpy.full(len(points), -1)
        places[chosen] = index
        distances = numpy.full(len(points), numpy.inf)
        distances[chosen] = distance
        return Placed(places, distances, numpy.arctan2(y - middles[:, 1], x - middles[:, 0]))


_BY_PLACE = ("points", "ways", "middles", "there")


class Placed(NamedTuple):
    # Of each point: the place on the profile, -1 where it is not on it, how far it is from there,
    # and the angle round the axis.
    places: numpy.ndarray
    distances: numpy.ndarray
    turns: numpy.ndarray


@dataclass(frozen=True)
class Part:
    # A shape, or a piece of one, and the lines its rows follow. size: its longest side.
    points: numpy.ndarray
    triangles: numpy.ndarray
    quad: float
    size: float
    guides: Sequence[Line] = ()

    @cached_property
    def facets(self) -> Facets:
        return Facets.of(self.points, self.triangles)

    @cached_property
    def walls(self) -> Walls:
        return triangle_tree(self.points, self.triangles)

    @cached_property
    def facing(self) -> NearestSearch:
        return NearestSearch(self.points, self.triangles)

    def piece(self, triangles: numpy.ndarray) -> Self:
        # triangles: their numbers.
        kept = self.triangles[triangles]
        size = float(numpy.ptp(self.points[kept].reshape(-1, 3), axis=0).max())
        return replace(self, triangles=kept, size=size)


def turned_bodies(part: Part, most: int = 4) -> list[Profile]:
    # Of at most so many axes; what lies on one is taken away before the next is looked for.
    facets = part.facets
    dice, bodies = numpy.random.default_rng(1), []
    left, whole = numpy.ones(len(part.triangles), dtype=bool), facets.areas.sum()
    for _ in range(most):
        areas = facets.areas * left
        if areas.sum() < _LEAST_LEFT * whole:
            break
        drawn = dice.choice(len(areas), _DRAWN, p=areas / areas.sum())
        axis = axis_of(facets, drawn, part.quad, part.size, dice)
        if axis is None:
            break
        found = _profiles_round(axis, part)
        covered = left & _covered(facets, found, part.quad)
        if (facets.areas * covered).sum() / whole < _LEAST_EXPLAINED:
            break
        left &= ~covered
        bodies += found
    return bodies


def _covered(facets: Facets, bodies: list[Profile], quad: float) -> numpy.ndarray:
    covered = numpy.zeros(len(facets.areas), dtype=bool)
    if not bodies:
        return covered
    axis = bodies[0].axis
    x, y, height = axis.reckoned(facets.middles)
    away, normals = numpy.hypot(x, y), facets.normals
    outwards = (normals @ axis.first * x + normals @ axis.second * y) / (away + 1e-12)
    places = numpy.stack((away, height), axis=1)
    ways = numpy.stack((outwards, normals @ axis.way), axis=1)
    for body in bodies:
        nearest, _ = body.places.nearest(places, ways, 1.2 * quad)
        covered |= (nearest >= 0) & (body.there.mean(axis=1)[nearest] > 0.5)
    return covered


@dataclass(frozen=True)
class _Cut:
    # All that a half plane meets.
    points: numpy.ndarray
    places: ProfilePlaces


def _profiles_round(axis: Axis, part: Part) -> list[Profile]:
    # The chains with the most of the circle behind them, one after the other.
    quad = part.quad
    section = _Section(axis, part)
    chains = [
        [
            evenly_spaced(chain, _STEP * quad)
            for chain in section.at(turn)
            if len(chain) > 3 and lengths_along(chain)[-1] > _SHORTEST * quad
        ]
        for turn in TURNS
    ]
    cuts = [_cut_of(each, quad) for each in chains]
    candidates = [(_agreed(chain, cuts, quad), chain) for each in chains[::3] for chain in each]
    candidates.sort(key=lambda candidate: -candidate[0])
    found: list[Profile] = []
    for agreed, chain in candidates:
        if agreed < _LEAST_AGREED * quad:
            break
        if found and share_off(chain, ways_out(chain), found, 1.2 * quad) < 0.5:
            continue
        found.append(_profile_from(chain, axis, cuts, quad))
    return found


def _cut_of(chains: list[numpy.ndarray], quad: float) -> _Cut | None:
    if not chains:
        return None
    points = numpy.concatenate(chains)
    ways = numpy.concatenate([ways_out(chain) for chain in chains])
    return _Cut(points, ProfilePlaces(points, ways, quad))


def ways_out(chain: numpy.ndarray) -> numpy.ndarray:
    # The way the surface looks along a chain.
    ahead = soft_unit(numpy.gradient(chain, axis=0))
    return numpy.stack((ahead[:, 1], -ahead[:, 0]), axis=1)


def _agreed(chain: numpy.ndarray, cuts: list[_Cut | None], quad: float) -> float:
    # For how much of the chain the surface is at the same place in most of the other cuts.
    points, ways = chain[::4], ways_out(chain)[::4]
    there = [
        cut.places.nearest(points, ways, quad)[0] >= 0
        if cut
        else numpy.zeros(len(points), dtype=bool)
        for cut in cuts
    ]
    return float((numpy.stack(there, axis=1).mean(axis=1) > 0.6).sum() * quad)


def share_off(
    points: numpy.ndarray, ways: numpy.ndarray, bodies: Iterable[Profile], reach: float
) -> float:
    # How much of a chain lies on none of the bodies.
    points, ways = points[::4], ways[::4]
    away = [body.places.nearest(points, ways, reach)[0] < 0 for body in bodies]
    return numpy.all(away, axis=0).mean() if away else 1.0


def _profile_from(
    chain: numpy.ndarray, axis: Axis, cuts: list[_Cut | None], quad: float
) -> Profile:
    ways = ways_out(chain)
    # How far the surface stands off the chain, by place and turn.
    off = numpy.full((len(chain), len(TURNS)), numpy.nan)
    for turn, cut in enumerate(cuts):
        if cut is None:
            continue
        nearest, _ = cut.places.nearest(chain, ways, quad)
        met = numpy.flatnonzero(nearest >= 0)
        off[met, turn] = ((cut.points[nearest[met]] - chain[met]) * ways[met]).sum(axis=1)
    middles, wider = _strayed(off, ways)
    points = chain + wider[:, None] * ways * 0.8
    swing = middles[:, :1] * numpy.cos(TURNS) + middles[:, 1:] * numpy.sin(TURNS)
    left = off - wider[:, None] - swing * ways[:, :1]
    there = numpy.abs(numpy.where(numpy.isnan(off), numpy.inf, left)) < _THERE * quad
    return Profile(axis, points, ways, middles, there, _STEP * quad)


def _strayed(off: numpy.ndarray, ways: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Where the middle is at each place, and how much wider the line is there: fitted to how the
    # surface stands off round it, over a few places at once.
    middles, wider = numpy.zeros((len(off), 2)), numpy.zeros(len(off))
    for place in range(len(off)):
        near = slice(max(0, place - 6), place + 7)
        known = ~numpy.isnan(off[near])
        if known.sum() < 20:
            continue
        turns = numpy.broadcast_to(TURNS, known.shape)[known]
        out = numpy.broadcast_to(ways[near, :1], known.shape)[known]
        swing = numpy.stack(
            (numpy.cos(turns) * out, numpy.sin(turns) * out, numpy.ones(len(turns))), axis=1
        )
        # The middle is held at the axis, or an arc of the circle would tear it away.
        held = numpy.diag([0.3 * len(turns) * 0.1] * 2 + [1e-9])
        fitted = numpy.linalg.lstsq(swing.T @ swing + held, swing.T @ off[near][known], rcond=None)[
            0
        ]
        middles[place], wider[place] = fitted[:2], fitted[2]
    for _ in range(20):
        middles[1:-1] = 0.25 * middles[:-2] + 0.5 * middles[1:-1] + 0.25 * middles[2:]
    return middles, wider


class _Section:
    # Half planes from an axis outwards, cutting a part.
    def __init__(self, axis: Axis, part: Part) -> None:
        self._triangles = part.triangles
        self._x, self._y, self._height = axis.reckoned(part.points)

    def at(self, turn: float) -> list[numpy.ndarray]:
        # Chains of places, by distance from the axis and height, where the surface is met.
        beyond = -numpy.sin(turn) * self._x + numpy.cos(turn) * self._y
        out = numpy.cos(turn) * self._x + numpy.sin(turn) * self._y
        ahead = beyond > 0
        met = self._triangles[numpy.ptp(ahead[self._triangles].astype(numpy.int8), axis=1) > 0]
        first, second = met, numpy.roll(met, -1, axis=1)
        crossing = ahead[first] != ahead[second]
        first, second = first[crossing], second[crossing]
        share = beyond[first] / (beyond[first] - beyond[second])
        out, height = (
            values[first] + share * (values[second] - values[first])
            for values in (out, self._height)
        )
        low, high = numpy.minimum(first, second), numpy.maximum(first, second)
        edges, found = list(zip(low.tolist(), high.tolist(), strict=True)), {}
        for edge, place in zip(edges, numpy.stack((out, height), axis=1), strict=True):
            found.setdefault(edge, place)
        # Two edges of every triangle are crossed, one of them back.
        back = ahead[first][::2]
        pairs = zip(edges[::2], edges[1::2], back.tolist(), strict=True)
        following = dict((other, one) if turned else (one, other) for one, other, turned in pairs)
        outside = {edge for edge, place in found.items() if place[0] >= 0}
        return [
            numpy.array([found[edge] for edge in chain]) for chain in _chains(following, outside)
        ]


def _chains(following: dict[Hashable, Hashable], kept: set[Hashable]) -> list[list[Hashable]]:
    # The links end to end, closed ones from the first that is met.
    before = {second: first for first, second in following.items()}
    chains, seen = [], set()
    for link in kept:
        if link not in seen:
            first = _run(link, before, kept)[-1]
            chains.append(_run(first, following, kept))
            seen.update(chains[-1])
    return chains


def _run(
    link: Hashable, following: dict[Hashable, Hashable], kept: set[Hashable]
) -> list[Hashable]:
    # From this one on to an end or, as where three walls meet, to one that was there already.
    run, seen = [link], {link}
    while (link := following.get(link)) in kept and link not in seen:
        run.append(link)
        seen.add(link)
    return run
