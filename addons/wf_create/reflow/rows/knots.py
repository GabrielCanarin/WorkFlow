# The places of a shape that have no equal on its other side, such as a buckle: hollows and tunnels
# too thin for the quads are closed, tongues get level rings, and the rest is woven again from many
# starts. The calmest result is kept.
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy

from ...services.polylines import Spots, point_tree, samples
from ...services.surface_grid import Grid
from ...services.surface_topology import face_normals, halves, quad_across, unit
from ..native import THREADS, NearestPlaces
from ..quad_mesh import QuadMesh, median_edge
from ..shape import Shape
from .judged import judged
from .made_mesh import without_loose
from .pits import without_pits
from .tongues import with_level_tongue
from .tunnels import without_tunnels
from .weave import Weave, longest_row

# In quads, how far round the odd places the work goes, and how much farther the weaving.
_ROUND = 3
_WEAVE_ROUND = 5
_GUIDES_ROUND = 4
_GUIDE_STEP = 0.3

_STARTS = 16
_AT_ONCE = 4
# The most quads that are replaced at once: a start takes one of these, then goes on with the last.
_PATCHES = (50, 80, 130)
_LAST_PATCH = 80
# When so many starts end with as good as the same cost, more only find it again.
_SAME = 0.05
_ENOUGH_ALIKE = 3
# How much longer the longest row may get, for each quad of the mesh.
_LONGER_ROW = 0.005


def without_knots(shape: Shape, mesh: QuadMesh) -> tuple[QuadMesh, Shape]:
    # Also the shape without the hollows that were closed: nothing may pull the outside into them.
    if shape.mirror is None or shape.unlike is None or not len(shape.unlike):
        return mesh, shape
    quad = median_edge(mesh)
    area = _Area(shape.unlike, quad)
    closed, tunnels = without_tunnels(mesh, area.near(mesh.points, _ROUND), quad)
    closed, pits = without_pits(closed, area.near(closed.points, _ROUND), quad)
    woven = _calmest(shape, without_loose(closed), area, longest_row(mesh.quads))
    gone = tunnels + pits
    return woven, _without_hollows(shape, woven, numpy.concatenate(gone), area) if gone else shape


class _Area:
    def __init__(self, places: numpy.ndarray, quad: float) -> None:
        self.quad = quad
        self._low, self._high = places.min(axis=0), places.max(axis=0)
        self._tree = point_tree(places)

    def near(self, points: numpy.ndarray, quads: float) -> numpy.ndarray:
        reach = quads * self.quad
        near = ((points > self._low - reach) & (points < self._high + reach)).all(axis=1)
        chosen = numpy.flatnonzero(near)
        if len(chosen):
            near[chosen] = self._tree.nearest(points[chosen])[1] < reach
        return near


@dataclass(frozen=True)
class _Woven:
    mesh: QuadMesh
    cost: float
    row: float


def _calmest(shape: Shape, mesh: QuadMesh, area: _Area, row: float) -> QuadMesh:
    longest = row + _LONGER_ROW
    found = list(_starts(shape, mesh, area, longest))
    short = [woven for woven in found if woven.row <= longest]
    if short:
        return min(short, key=lambda woven: woven.cost).mesh
    return min(found, key=lambda woven: woven.cost + 1e3 * woven.row).mesh


def _starts(shape: Shape, mesh: QuadMesh, area: _Area, longest: float) -> Iterator[_Woven]:
    weave, guides = Weave(shape.points, shape.triangles, area.quad), _guides_near(shape, area)
    costs: list[float] = []

    def start(number: int) -> _Woven:
        chance = numpy.random.default_rng([0, number])
        woven = mesh
        for largest in (_PATCHES[number % len(_PATCHES)], _LAST_PATCH):
            woven = _rewoven(woven, weave, area, largest, chance)
        level = with_level_tongue(woven, area.near(woven.points, _ROUND), shape, area.quad)
        woven = woven if level is None else level
        return _Woven(woven, _cost(woven, area, guides), longest_row(woven.quads))

    with ThreadPoolExecutor(max(1, min(_AT_ONCE, THREADS))) as pool:
        for first in range(0, _STARTS, _AT_ONCE):
            for woven in pool.map(start, range(first, first + _AT_ONCE)):
                yield woven
                if woven.row <= longest:
                    costs.append(woven.cost)
            if costs and sum(cost < min(costs) + _SAME for cost in costs) >= _ENOUGH_ALIKE:
                return


def _rewoven(
    mesh: QuadMesh, weave: Weave, area: _Area, largest: int, chance: numpy.random.Generator
) -> QuadMesh:
    # The weaving goes through the vertices in their order: another order finds other ways.
    order = chance.permutation(len(mesh.points))
    mesh = QuadMesh(mesh.points[order], numpy.argsort(order)[mesh.quads])
    chosen = area.near(mesh.points, _WEAVE_ROUND)[mesh.quads].any(axis=1)
    return weave(mesh, ~chosen, largest)


@dataclass(frozen=True)
class _Guides:
    places: Spots
    ways: numpy.ndarray


def _guides_near(shape: Shape, area: _Area) -> _Guides | None:
    places, ways = samples(shape.guides, _GUIDE_STEP * area.quad)
    if not len(places):
        return None
    near = area.near(places, _GUIDES_ROUND)
    near = near if near.any() else ~near
    return _Guides(point_tree(places[near]), ways[near])


def _cost(mesh: QuadMesh, area: _Area, guides: _Guides | None) -> float:
    # What the eye sees in the area: irregular vertices, worse when two are close or one has six
    # edges, then slanted quads, uneven rows and rows aslant to the guides. The area and two rows
    # round it show all there is to see.
    inside = area.near(mesh.points, _ROUND)
    chosen = inside[mesh.quads].any(axis=1)
    for _ in range(2):
        touched = numpy.zeros(len(mesh.points), dtype=bool)
        touched[mesh.quads[chosen]] = True
        chosen = touched[mesh.quads].any(axis=1)
    used, own = numpy.unique(mesh.quads[chosen], return_inverse=True)
    mesh, inside = QuadMesh(mesh.points[used], own.reshape(-1, 4)), inside[used]
    seen = inside[mesh.quads].any(axis=1)
    marks = judged(mesh)
    aslant = 0.0 if guides is None else _aslant(mesh, mesh.quads[seen], guides, area.quad)
    return (
        30 * aslant
        + _irregular_cost(mesh, inside, area.quad)
        + 100 * numpy.clip((marks.slant[seen] - 25) / 35, 0, 1).mean()
        + 25 * numpy.clip((marks.jump[seen] - 1.5) / 1.3, 0, 1).mean()
        + 50 * numpy.clip((marks.bend[seen] - 12) / 35, 0, 1).mean()
    )


def _irregular_cost(mesh: QuadMesh, inside: numpy.ndarray, quad: float) -> float:
    valence = Grid.of(mesh.quads, len(mesh.points)).valence
    odd = numpy.flatnonzero((valence != 4) & (valence > 0) & inside)
    cost = 1 + 0.8 * ((valence[odd] > 5) | (valence[odd] < 3))
    if len(odd) > 1:
        tree = point_tree(mesh.points[odd])
        beside = [tree.find_n(place, 2)[1][2] for place in mesh.points[odd].tolist()]
        cost += 0.6 * (numpy.array(beside) < 3 * quad)
    return float(cost.sum())


def _aslant(mesh: QuadMesh, quads: numpy.ndarray, guides: _Guides, quad: float) -> float:
    corners = mesh.points[quads]
    hits = [guides.places.find(place) for place in corners.mean(axis=1).tolist()]
    near = numpy.array([hit[2] for hit in hits]) < 1.5 * quad
    if not near.any():
        return 0.0
    corners, ways = corners[near], guides.ways[[hit[1] for hit in hits]][near]
    normals = unit(quad_across(corners))
    ways = unit(ways - (ways * normals).sum(axis=1)[:, None] * normals)
    along = unit(corners[:, 1] - corners[:, 0] + corners[:, 2] - corners[:, 3])
    angle = numpy.degrees(numpy.arccos(numpy.clip(numpy.abs((along * ways).sum(axis=1)), 0, 1)))
    return float(numpy.clip((numpy.minimum(angle, 90 - angle) - 8) / 25, 0, 1).mean())


def _without_hollows(shape: Shape, mesh: QuadMesh, gone: numpy.ndarray, area: _Area) -> Shape:
    walls = halves(numpy.arange(4 * len(gone)).reshape(-1, 4))
    corners = shape.points[shape.triangles]
    near = numpy.flatnonzero(area.near(corners.mean(axis=1), _ROUND + 1))
    middles = corners[near].mean(axis=1)
    _, ways, _, to_gone = NearestPlaces(gone.reshape(-1, 3), walls)(middles)
    to_mesh = NearestPlaces(mesh.points, halves(mesh.quads))(middles)[3]
    normals = face_normals(shape.points, shape.triangles[near])[0]
    hidden = (to_gone < to_mesh - 0.1 * area.quad) & ((ways * normals).sum(axis=1) > 0)
    triangles = numpy.delete(shape.triangles, near[hidden], axis=0)
    used, own = numpy.unique(triangles, return_inverse=True)
    return shape.replaced(shape.points[used], own.reshape(-1, 3))
