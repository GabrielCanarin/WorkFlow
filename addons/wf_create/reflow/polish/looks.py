# What the eye minds in the rows of a mesh, quad by quad and vertex by vertex. Lengths are in quads
# and angles in degrees.
from functools import cached_property

import numpy

from ...services.polylines import point_tree
from ...services.surface_grid import Grid, lengths_of
from ...services.surface_topology import cross, quad_across, quad_vertex_normals, unit
from ..quad_mesh import QuadMesh
from ..rows.judged import QuadMarks, judged
from .patches import GuidesSeen

# How far a row is followed to see whether it runs into itself.
_ROW_STEPS = 170
# Of the turn from one edge to the next: how much of it the eye minds.
_MINDED_TURN = 0.7
_SPIRAL_TOO_FAR = -1


def ramp(values: numpy.ndarray, low: float, high: float) -> numpy.ndarray:
    # From nothing at `low` to one at `high`.
    return numpy.clip((values - low) / (high - low), 0, 1)


def away_from(points: numpy.ndarray, places: numpy.ndarray) -> numpy.ndarray:
    # From each place to the nearest point.
    if not len(points) or not len(places):
        return numpy.full(len(places), numpy.inf)
    return point_tree(points).nearest(places)[1]


class Looks:
    def __init__(self, mesh: QuadMesh, guides: GuidesSeen) -> None:
        self.mesh, self.guides = mesh, guides
        self.grid = Grid.of(mesh.quads, len(mesh.points))
        self.lengths = lengths_of(mesh.points, self.grid)
        self.quad = float(numpy.median(self.lengths))
        self.normals = quad_vertex_normals(mesh.points, mesh.quads)
        corners = mesh.points[mesh.quads]
        self.middles, self.facing = corners.mean(axis=1), unit(quad_across(corners))

    @cached_property
    def marks(self) -> QuadMarks:
        return judged(self.mesh)

    @cached_property
    def from_guide(self) -> numpy.ndarray:
        return away_from(self.guides.points, self.middles) / self.quad

    @cached_property
    def sides(self) -> tuple[numpy.ndarray, numpy.ndarray]:
        # The length and the width of each quad.
        a, b, c, d = self.lengths[self.grid.edge].T
        return (a + c) / 2, (b + d) / 2

    def crooked(self) -> numpy.ndarray:
        return ramp(self.marks.slant, 25, 60)

    def uneven(self) -> numpy.ndarray:
        return numpy.maximum(ramp(self.marks.jump, 1.5, 2.8), ramp(self.marks.taper, 1.45, 2.6))

    def wavy(self) -> numpy.ndarray:
        # A smooth curve turns evenly, a wave does not. Away from the guides a row should run
        # straight on over the surface and not swing round.
        side = numpy.flatnonzero(self.grid.straight_on >= 0)
        after = self.grid.straight_on[side]
        turn = numpy.full(len(self.grid.straight_on), numpy.nan)
        turn[side] = self._turns(side, after)
        change = numpy.abs(turn[side] - turn[after])
        wave = _MINDED_TURN * numpy.where(numpy.isnan(change), numpy.abs(turn[side]), change)
        swing = numpy.nan_to_num(numpy.abs(turn[side] + turn[after]))
        waves, swings = (self._worst(values, side, after) for values in (wave, swing))
        swings = ramp(swings, 20, 55) * (self.from_guide > 1.5)
        return numpy.maximum(ramp(waves, 9, 35), 0.8 * swings)

    def _turns(self, side: numpy.ndarray, after: numpy.ndarray) -> numpy.ndarray:
        # How much a row turns to the left on the surface at the end of each side.
        points, grid = self.mesh.points, self.grid
        normals = self.normals[grid.end[side]]
        one, other = (points[grid.end[each]] - points[grid.start[each]] for each in (side, after))
        one, other = (way - (way * normals).sum(axis=1)[:, None] * normals for way in (one, other))
        aside = (cross(one, other) * normals).sum(axis=1)
        return numpy.degrees(numpy.arctan2(aside, (one * other).sum(axis=1)))

    def _worst(
        self, values: numpy.ndarray, side: numpy.ndarray, after: numpy.ndarray
    ) -> numpy.ndarray:
        worst = numpy.zeros(len(self.mesh.quads))
        for each in (side, after):
            numpy.maximum.at(worst, each // 4, values)
        return worst

    def spiral(self) -> numpy.ndarray:
        # Going straight on, a row comes back as its own neighbour, still going the same way.
        grid = self.grid
        way = grid.edge.ravel() * 2 + (grid.start > grid.end)
        opposite = numpy.arange(len(way)).reshape(-1, 4)[:, [2, 3, 0, 1]].ravel()
        wanted = way[opposite] ^ 1
        # A row that ends stays at a last side that is no way of any.
        onward, ways = numpy.append(grid.straight_on, -1), numpy.append(way, _SPIRAL_TOO_FAR)
        at, met = numpy.arange(len(way)), numpy.zeros(len(way), dtype=bool)
        for _ in range(_ROW_STEPS):
            at = onward[at]
            met |= ways[at] == wanted
        return met.reshape(-1, 4).any(axis=1)

    def aslant(self) -> numpy.ndarray:
        # Near a guide the rows run along it or square to it. Not a number far from all guides.
        slant = numpy.full(len(self.middles), numpy.nan)
        near = numpy.flatnonzero(self.from_guide < 3.5)
        if not len(near):
            return slant
        facing = self.facing[near]
        a, b, c, d = self.mesh.points[self.mesh.quads[near]].transpose(1, 0, 2)
        way = self.guides.ways[self.guides.tree.nearest(self.middles[near])[0]]
        way = unit(way - (way * facing).sum(axis=1)[:, None] * facing + 1e-12)
        cosine = numpy.clip(numpy.abs((unit(b - a + c - d) * way).sum(axis=1)), 0, 1)
        angle = numpy.degrees(numpy.arccos(cosine))
        slant[near] = ramp(numpy.minimum(angle, 90 - angle), 10, 35)
        return slant


def irregular(looks: Looks) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The irregular vertices and what each one costs: more in a smooth place, in a pair, with six
    # edges or more and beside a corner of a guide. A small round piece cannot do without them.
    grid, guides, quad = looks.grid, looks.guides, looks.quad
    used = numpy.bincount(grid.start, minlength=len(grid.valence)) > 0
    found = numpy.flatnonzero((grid.valence != 4) & used & ~grid.border)
    places, valence = looks.mesh.points[found], grid.valence[found]
    away = away_from(guides.points, places) / quad
    cost = numpy.where(away > 1.3, 1.0, 0.7)
    cost *= numpy.where(away > 2.5, 0.8, 0.4) + 0.8 * _roughness(looks)[found]
    if len(found) > 1:
        tree = point_tree(places)
        others = numpy.array([tree.find_n(place, 2)[1][2] for place in places.tolist()])
        cost *= numpy.where(others < 3.2 * _edges_there(looks)[found], 1.6, 1.0)
    cost *= numpy.where((valence > 5) | (valence < 3), 1.8, 1.0)
    cost *= numpy.where(away_from(guides.corners, places) < 2 * quad, 1.3, 1.0)
    for middle, radius in guides.small_rounds:
        cost[numpy.linalg.norm(places - middle, axis=1) < 1.5 * radius] *= 0.3
    return found, cost


def _roughness(looks: Looks) -> numpy.ndarray:
    # How uneven or crooked the worst quad of each vertex is.
    marks, quads = looks.marks, looks.mesh.quads
    rough = numpy.zeros(len(looks.mesh.points))
    worst = numpy.maximum(ramp(marks.jump, 1.25, 1.8), ramp(marks.slant, 35, 55))
    numpy.maximum.at(rough, quads, worst[:, None])
    return rough


def _edges_there(looks: Looks) -> numpy.ndarray:
    # The mean length of the edges of each vertex.
    grid = looks.grid
    total = numpy.bincount(grid.pairs.ravel(), numpy.repeat(looks.lengths, 2), len(grid.valence))
    return total / numpy.maximum(grid.valence, 1)
