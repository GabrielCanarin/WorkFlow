# A strict mark for a mesh, from 0 to 100, from the mesh, the shape and its guides alone: how much
# is wrong in each patch, the worst faults first, and the mean over the patches that can be seen.
import ctypes

import numpy

from ...services.surface_topology import unit
from ..native import LIBRARY, THREADS, NearestPlaces, address, as_doubles
from ..quad_mesh import QuadMesh
from ..shape import Shape
from .looks import Looks, away_from, irregular, ramp
from .patches import GuidesSeen, Members, Patches

# The points that a patch loses when all of it has the fault, for `irregular` for each vertex, and
# the most that one fault can take.
_COST = {
    "guide lost": 60,
    "no row beside": 12,
    "crooked": 110,
    "wavy": 75,
    "uneven": 70,
    "crushed": 70,
    "irregular": 10,
    "spiral": 45,
    "aslant": 45,
    "one-sided": 22,
    "off the shape": 60,
}
_MOST = 60
# How much the worst faults of a patch weigh, one after the other, and each of the rest.
_WORST, _REST = (1, 0.6, 0.35), 0.2
_SOFTNESS = 90
# The fewest quads, guide places and vertices that say something about a patch.
_FEWEST_QUADS, _FEWEST_ON_GUIDE, _FEWEST_VERTICES = 15, 8, 15
# Of the radius: how far from the middle of a patch a guide and an opening count.
_GUIDES_PART, _OPENING_PART = 0.9, 0.8
_FEWEST_OPEN_EDGES = 3
# In quads: a place near one that has no equal on the other side is not compared.
_NEAR_UNLIKE = 3
# The places looked at along an edge.
_ON_EDGE = 6


class Judge:
    def __init__(self, shape: Shape) -> None:
        self._shape = shape
        self._patches, self._guides = Patches(shape), GuidesSeen(shape.guides, shape.quad)

    def mark(self, mesh: QuadMesh) -> float:
        faults, quads = self.faults(mesh)
        seen = ~self._patches.hidden & (quads >= _FEWEST_QUADS)
        if not seen.any():
            return 0.0
        costs = numpy.stack([_COST[name] * values for name, values in faults.items()], axis=1)
        worst = numpy.sort(numpy.minimum(costs, _MOST), axis=1)[:, ::-1]
        lost = worst[:, :3] @ numpy.array(_WORST) + _REST * worst[:, 3:].sum(axis=1)
        return float((100 * numpy.exp(-lost / _SOFTNESS))[seen].mean())

    def faults(self, mesh: QuadMesh) -> tuple[dict[str, numpy.ndarray], numpy.ndarray]:
        # The share of each patch that has each fault, and how many quads lie in it.
        patches, looks = self._patches, Looks(mesh, self._guides)
        quads = patches.members(patches.turned(looks.middles, looks.facing))
        slant = looks.aslant()
        beside = numpy.flatnonzero(~numpy.isnan(slant))
        rows = patches.turned(looks.middles[beside], looks.facing[beside])
        slanted = patches.members(rows).mean(slant[beside], _FEWEST_ON_GUIDE)
        at, cost = irregular(looks)
        vertices = patches.members(patches.turned(mesh.points[at], looks.normals[at]))
        lost, bare = self._on_guides(looks)
        faults = {
            "guide lost": lost,
            "no row beside": bare,
            "crooked": quads.mean(looks.crooked()),
            "wavy": quads.mean(looks.wavy()),
            "uneven": quads.mean(looks.uneven()),
            "crushed": _crushed(looks, quads),
            "irregular": vertices.total(cost),
            "spiral": quads.mean(looks.spiral()),
            "aslant": slanted,
            "one-sided": self._one_sided(looks),
            "off the shape": self._off_shape(looks),
        }
        return faults, quads.count

    def _on_guides(self, looks: Looks) -> tuple[numpy.ndarray, numpy.ndarray]:
        # The guides without an edge on them, and those without a thin row beside them.
        guides = self._guides
        members = self._patches.members(guides.points, _GUIDES_PART)
        missing = [~each for each in _covered(looks, guides)]
        lost, bare = (members.mean(each.astype(float), _FEWEST_ON_GUIDE) for each in missing)
        return lost, bare

    def _one_sided(self, looks: Looks) -> numpy.ndarray:
        # Vertices without an equal on the other side of the mirror.
        shape, mesh = self._shape, looks.mesh
        if shape.mirror is None:
            return numpy.zeros(len(self._patches))
        compared = numpy.zeros(len(mesh.points), dtype=bool)
        compared[mesh.quads] = True
        if shape.unlike is not None and len(shape.unlike):
            away = away_from(shape.unlike, mesh.points)
            compared &= away >= _NEAR_UNLIKE * looks.quad
        away = away_from(mesh.points, shape.mirrored(mesh.points)) / looks.quad
        members = self._patches.members(self._patches.turned(mesh.points, looks.normals)[compared])
        return members.mean(ramp(away, 0.2, 0.6)[compared], _FEWEST_VERTICES)

    def _off_shape(self, looks: Looks) -> numpy.ndarray:
        # Places of the shape that the mesh passes at a distance or at a slant. An opening of the
        # mesh is all lost.
        patches, mesh, grid = self._patches, looks.mesh, looks.grid
        triangles = numpy.concatenate((mesh.quads[:, [0, 1, 2]], mesh.quads[:, [0, 2, 3]]))
        _, normals, _, away = NearestPlaces(mesh.points, triangles)(patches.places)
        cosine = numpy.clip(numpy.abs((normals * patches.normals).sum(axis=1)), 0, 1)
        lean = 0.5 * ramp(numpy.degrees(numpy.arccos(cosine)), 25, 60)
        off = numpy.maximum(ramp(away / looks.quad, 0.12, 0.4), lean)
        share = patches.members(patches.rows).mean(off)
        borders = mesh.points[grid.pairs[grid.uses == 1]].mean(axis=1)
        openings = patches.members(borders, _OPENING_PART).count
        return numpy.where(openings >= _FEWEST_OPEN_EDGES, 1, share)


def _crushed(looks: Looks, quads: Members) -> numpy.ndarray:
    # Much narrower than most quads of the patch, or very long. Not beside a guide: rows are thin
    # there, and only a very long quad counts.
    one, other = looks.sides
    long = numpy.maximum(one, other) / numpy.minimum(one, other)
    narrow, away = numpy.minimum(one, other), looks.from_guide > 1.1
    alone = (long > 6) | ((long > 3) & away)
    among = narrow[quads.rows] < 0.6 * quads.median(narrow)[quads.patch]
    crushed = alone[quads.rows] | (among & away[quads.rows])
    return numpy.bincount(quads.patch, crushed, len(quads.count)) / numpy.maximum(quads.count, 1)


def _covered(looks: Looks, guides: GuidesSeen) -> tuple[numpy.ndarray, numpy.ndarray]:
    # For each place of the guides: whether an edge runs on it, and whether one runs beside it.
    points, pairs = looks.mesh.points, looks.grid.pairs
    start, end = points[pairs[:, 0]], points[pairs[:, 1]]
    parts = numpy.linspace(0, 1, _ON_EDGE)[:, None]
    places = start[:, None] * (1 - parts) + end[:, None] * parts
    edges = numpy.repeat(unit(end - start), _ON_EDGE, axis=0)
    given = [as_doubles(each) for each in (guides.points, guides.ways, places, edges)]
    count = len(guides.points)
    covered, beside = numpy.zeros((2, count), dtype=numpy.int8)
    LIBRARY.guides_covered(
        count,
        address(given[0]),
        address(given[1]),
        len(edges),
        address(given[2]),
        address(given[3]),
        ctypes.c_double(looks.quad),
        address(covered),
        address(beside),
        THREADS,
    )
    return covered > 0, beside > 0
