# Soft edges that a search for corners misses: where a sheet or a plate ends in a round border. The
# shape is evened at the size of a quad, and the lines follow where it turns the most.
from collections import defaultdict
from dataclasses import dataclass

import numpy

from ...services.polylines import length_of
from ...services.surface_topology import blur_rounds, cross, neighbour_mean, vertex_sum
from ..quad_mesh import edges_of
from ..vectors import unit
from .evened import median_length, vertex_normals
from .open_ends import Meeting, OpenEnds, run_together

# In degrees within a quad: how much a crest turns the surface, and the share of it that is enough
# to look for one.
_TURN, _LOOKED_AT = 70.0, 0.6
# In quads: what the normals are evened over, the shortest piece and the gap two pieces close.
_BLUR, _SHORTEST, _GAP = 0.35, 0.5, 1.2
# The shares of itself and of its neighbours that a normal is evened with, and the rounds that the
# bends are.
_OWN, _BESIDE, _BEND_ROUNDS = 0.4, 0.6, 3
# As cosines: how well two ends face each other and how well the way over the gap has to follow
# them. Closer than this many quads the way over says nothing.
_FACING, _AHEAD, _TOUCHING = 0.6, 0.6, 0.15
# A chain of more points that comes back to its start is a ring.
_RING = 8


@dataclass(frozen=True)
class Crest:
    points: numpy.ndarray
    # The bend at each point, 1 for what a crest needs.
    bends: numpy.ndarray
    closed: bool


@dataclass(frozen=True)
class _Triangles:
    corners: numpy.ndarray
    normals: numpy.ndarray
    # Twice the area.
    sizes: numpy.ndarray
    # Against each corner the side it does not touch.
    opposite: list[numpy.ndarray]


@dataclass(frozen=True)
class _Bend:
    # At every vertex the strongest bend, the way it runs and how it grows along that way.
    strength: numpy.ndarray
    way: numpy.ndarray
    growth: numpy.ndarray


def crest_lines(
    points: numpy.ndarray, triangles: numpy.ndarray, quad: float, shortest: float
) -> list[Crest]:
    # shortest: in quads, of the lines that come out.
    return [
        crest
        for crest in joined(_pieces(points, triangles, quad), quad)
        if length_of(crest.points) > shortest * quad and numpy.median(crest.bends) > 1
    ]


def _pieces(points: numpy.ndarray, triangles: numpy.ndarray, quad: float) -> list[Crest]:
    bend = _bend(points, triangles, quad)
    needed = numpy.radians(_TURN) / quad
    bent = bend.strength[triangles].min(axis=1) > needed * _LOOKED_AT
    places, strengths, links = _tops(points, triangles[bent], bend)
    pieces = []
    for chain, closed in _chains(links):
        line = numpy.array([places[place] for place in chain])
        if length_of(line) > _SHORTEST * quad:
            bends = numpy.array([strengths[place] for place in chain]) / needed
            pieces.append(Crest(line, bends, closed))
    return pieces


def _bend(points: numpy.ndarray, triangles: numpy.ndarray, quad: float) -> _Bend:
    pairs = edges_of(triangles)
    normals = vertex_normals(points, triangles)
    edge = median_length(points, pairs)
    for _ in range(int(max(2, blur_rounds(_BLUR * quad, edge)))):
        normals = _OWN * normals + _BESIDE * neighbour_mean(normals, pairs)
    given = _triangles(points, triangles)
    bends = _on_vertices(_triangle_bends(given, unit(normals)[triangles]), triangles, given.sizes)
    for _ in range(_BEND_ROUNDS):
        bends = 0.5 * bends + 0.5 * neighbour_mean(bends, pairs)
    values, ways = numpy.linalg.eigh(bends.reshape(-1, 3, 3))
    strength, way = values[:, 2], ways[:, :, 2]
    slope = sum(
        strength[triangles[:, corner], None] * cross(given.normals, given.opposite[corner])
        for corner in range(3)
    )
    slope = _on_vertices(slope / given.sizes[:, None], triangles, given.sizes)
    slope = 0.5 * slope + 0.5 * neighbour_mean(slope, pairs)
    return _Bend(strength, way, (slope * way).sum(axis=1))


def _triangles(points: numpy.ndarray, triangles: numpy.ndarray) -> _Triangles:
    corners = points[triangles]
    across = cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    return _Triangles(
        corners,
        unit(across),
        numpy.linalg.norm(across, axis=1) + 1e-30,
        [corners[:, (at + 2) % 3] - corners[:, (at + 1) % 3] for at in range(3)],
    )


def _triangle_bends(given: _Triangles, normals: numpy.ndarray) -> numpy.ndarray:
    # How the normals turn over each triangle, as a symmetric matrix that lies in its plane.
    change = sum(
        numpy.einsum("ni,nj->nij", normals[:, corner], cross(given.normals, given.opposite[corner]))
        for corner in range(3)
    )
    change /= given.sizes[:, None, None]
    along = unit(given.corners[:, 1] - given.corners[:, 0])
    aside = cross(given.normals, along)

    def part(one: numpy.ndarray, other: numpy.ndarray) -> numpy.ndarray:
        return numpy.einsum("ni,nij,nj->n", one, change, other)

    mixed = 0.5 * (part(along, aside) + part(aside, along))
    shares = (
        (part(along, along), along, along),
        (mixed, along, aside),
        (mixed, aside, along),
        (part(aside, aside), aside, aside),
    )
    return sum(numpy.einsum("n,ni,nj->nij", *share) for share in shares).reshape(-1, 9)


def _on_vertices(
    values: numpy.ndarray, triangles: numpy.ndarray, sizes: numpy.ndarray
) -> numpy.ndarray:
    count, corners = int(triangles.max()) + 1, triangles.ravel()
    weight = numpy.bincount(corners, numpy.repeat(sizes, 3), count)
    weighted = numpy.repeat(values * sizes[:, None], 3, axis=0)
    # A point that no triangle uses has no weight.
    return vertex_sum(count, corners, weighted) / numpy.maximum(weight, 1e-30)[:, None]


def _tops(
    points: numpy.ndarray, triangles: numpy.ndarray, bend: _Bend
) -> tuple[dict[int, numpy.ndarray], dict[int, float], dict[int, list[int]]]:
    # A crest crosses an edge where the bend stops growing along its own way. By the number of the
    # edge: the place, the bend there and the edges the crest goes on to.
    following = numpy.roll(triangles, -1, axis=1)
    ways = bend.way[triangles]
    same = numpy.where((ways * ways[:, :1]).sum(axis=2) > 0, 1, -1)
    same[:, 0] = 1
    growth = bend.growth[triangles] * same
    ahead = numpy.roll(growth, -1, axis=1)
    crossed = growth * ahead < 0
    way = unit((ways * same[:, :, None]).sum(axis=1))
    rising = ((points[following] - points[triangles]) * way[:, None]).sum(axis=2) * (ahead - growth)
    top = (crossed.sum(axis=1) == 2) & (numpy.where(crossed, rising, 0).sum(axis=1) < 0)

    start, end = triangles[crossed], following[crossed]
    share = growth[crossed] / (growth[crossed] - ahead[crossed])
    places = points[start] * (1 - share)[:, None] + points[end] * share[:, None]
    strengths = bend.strength[start] * (1 - share) + bend.strength[end] * share
    names = numpy.minimum(triangles, following) * len(points) + numpy.maximum(triangles, following)
    links = defaultdict(list)
    for one, other in names[top][crossed[top]].reshape(-1, 2).tolist():
        links[one].append(other)
        links[other].append(one)
    found = names[crossed].tolist()
    by_edge = dict(zip(found, places, strict=True)), dict(zip(found, strengths, strict=True))
    return *by_edge, links


def _chains(links: dict[int, list[int]]) -> list[tuple[list[int], bool]]:
    # Ends first, so that only rings are left to start in the middle.
    chains, seen = [], set()
    for start in sorted(links, key=lambda place: len(links[place])):
        if start in seen:
            continue
        chain, following = [], start
        while following is not None:
            chain.append(following)
            seen.add(following)
            following = next((place for place in links[following] if place not in seen), None)
        chains.append((chain, len(chain) > _RING and start in links[chain[-1]]))
    return chains


def joined(crests: list[Crest], quad: float) -> list[Crest]:
    # Pieces that go on in one another across a small gap, the closest ends first.
    lines = dict(enumerate(crests))
    ends = OpenEnds(len(crests), Meeting(_GAP * quad, _FACING, _AHEAD, _TOUCHING * quad))
    for number, crest in lines.items():
        if not crest.closed:
            ends.add(number, crest.points)
    while pair := ends.next_pair():
        one, other = (end // 2 for end in pair)
        first, second = lines[one], lines.pop(other)
        points, bends = (
            run_together(getattr(first, name), getattr(second, name), pair)
            for name in ("points", "bends")
        )
        lines[one] = Crest(points, bends, closed=False)
        ends.add(one, points)
    return list(lines.values())
