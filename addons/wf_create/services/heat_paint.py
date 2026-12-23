# What the user painted over the heat map: for each vertex, how much of the map is covered and the
# heat laid on it. Every dab brings the heat under it closer to a goal, so dabs add up to one cover
# and one heat however many there are. Places are in the space of the engine.
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Self

import bpy
import numpy

from ..core.contract import HEAT_PAINT
from ..core.mirror import Plane
from .polylines import point_tree

# The surroundings of a dab reach this many times its radius and count at this many places.
_AROUND, _WITNESSES = 1.6, 16
# Of a dense mesh, this many vertices are enough to find those places.
_SEARCHED = 5_000
# Keeps a single one from taking over the vertices right beside it, in squares of the radius.
_SOFT = 0.01
# How many cells the longest side of a mesh is divided into.
_CELLS = 48
# Paint is smooth: this many places of a dense mesh are enough to read it anywhere, from the
# nearest ones on the same wall.
_READ, _NEAREST = 200_000, 6

# The heat of the vertices with those numbers.
HeatAt = Callable[[numpy.ndarray], numpy.ndarray]


@dataclass(frozen=True)
class Dab:
    centre: numpy.ndarray
    # Which way the surface under the brush faces. Walls that face away are not touched.
    facing: numpy.ndarray
    radius: float
    share: float
    # The heat it brings: the same everywhere, or following what is around at some places.
    heat: numpy.ndarray | float = 0.5
    witnesses: numpy.ndarray | None = None

    def to(self, heat: float) -> Self:
        return replace(self, heat=heat, witnesses=None)


class Ground:
    # The vertices to paint on, sorted into cells: a dab only looks at the ones around it.
    def __init__(self, places: numpy.ndarray, facing: numpy.ndarray) -> None:
        self.places, self.facing = places.astype(numpy.float32), facing.astype(numpy.float32)
        self._low = self.places.min(axis=0) if len(places) else numpy.zeros(3)
        size = float(numpy.ptp(self.places, axis=0).max()) if len(places) else 0.0
        self._cell = max(size, 1e-9) / (_CELLS - 1)
        cells = self._cells(self.places) @ (_CELLS**2, _CELLS, 1)
        self._order = numpy.argsort(cells, kind="stable")
        self._starts = numpy.searchsorted(cells[self._order], numpy.arange(_CELLS**3 + 1))

    def _cells(self, places: numpy.ndarray) -> numpy.ndarray:
        return numpy.clip((places - self._low) / self._cell, 0, _CELLS - 1).astype(numpy.int64)

    def near(
        self, dab: Dab, reach: float, enough: int | None = None
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        # With `enough`, only some of them, spread evenly.
        first, last = self._cells(dab.centre - reach), self._cells(dab.centre + reach)
        rows = [
            self._order[self._starts[row + first[2]] : self._starts[row + last[2] + 1]]
            for x in range(first[0], last[0] + 1)
            for row in range(
                (x * _CELLS + first[1]) * _CELLS, (x * _CELLS + last[1]) * _CELLS + 1, _CELLS
            )
        ]
        beside = numpy.concatenate(rows)
        if enough is not None:
            beside = beside[:: len(beside) // enough + 1]
        away = self.places.take(beside, axis=0) - dab.centre
        distance = numpy.sqrt(numpy.einsum("ij,ij->i", away, away))
        close = distance < reach
        beside, distance = beside[close], distance[close]
        facing = self.facing.take(beside, axis=0) @ dab.facing > 0
        return beside[facing], distance[facing]


@dataclass(frozen=True)
class Canvas:
    ground: Ground
    # A row for each vertex: the share of the map covered and the heat laid on it.
    paint: numpy.ndarray

    def apply(self, dab: Dab) -> None:
        under, distance = self.ground.near(dab, dab.radius)
        if not len(under):
            return
        share = dab.share * (1 - (distance / dab.radius) ** 2) ** 2
        cover, heat = self.paint[under].T * (1 - share)
        heat += share * _goal(dab, self.ground.places[under])
        self.paint[under] = numpy.stack((cover + share, heat), axis=1)


def unpainted(count: int) -> numpy.ndarray:
    return numpy.zeros((count, 2), dtype=numpy.float32)


def painted_heat(automatic: numpy.ndarray, paint: numpy.ndarray) -> numpy.ndarray:
    return automatic * (1 - paint[:, 0]) + paint[:, 1]


def surroundings(ground: Ground, dab: Dab, heat_at: HeatAt) -> Dab | None:
    # The dab that makes what is under the brush like what is around it.
    near, distance = ground.near(dab, _AROUND * dab.radius, _SEARCHED)
    ring = near[distance > dab.radius]
    if not len(ring):
        return None
    chosen = ring[numpy.linspace(0, len(ring) - 1, min(_WITNESSES, len(ring))).astype(int)]
    return replace(dab, witnesses=ground.places[chosen], heat=heat_at(chosen))


def reflections(dab: Dab, planes: Sequence[Plane]) -> list[Dab]:
    dabs = [dab]
    for plane in planes:
        dabs += [_reflected(other, plane) for other in dabs]
    return dabs


def sampled_paint(
    places: numpy.ndarray,
    facing: numpy.ndarray,
    paint: numpy.ndarray,
    wanted: numpy.ndarray,
    wanted_facing: numpy.ndarray,
) -> numpy.ndarray:
    # The paint of a mesh, read at the places of another one that lies over it.
    step = len(places) // _READ + 1
    known, known_facing = places[::step], facing[::step]
    tree, count = point_tree(known), min(_NEAREST, len(known))
    near = numpy.array(
        [[index for _, index, _ in tree.find_n(place, count)] for place in wanted.tolist()]
    ).reshape(-1, count)
    # They come from the nearest to the farthest. When none faces the same way, the nearest does.
    first = ((known_facing[near] * wanted_facing[:, None]).sum(axis=2) > 0).argmax(axis=1)
    return paint[::step][near[numpy.arange(len(near)), first]]


def read_paint(mesh: bpy.types.Mesh) -> numpy.ndarray | None:
    attribute = mesh.attributes.get(HEAT_PAINT)
    if attribute is None or attribute.data_type != "FLOAT2" or attribute.domain != "POINT":
        return None
    paint = unpainted(len(mesh.vertices))
    attribute.data.foreach_get("vector", paint.ravel())
    return paint


def write_paint(mesh: bpy.types.Mesh, paint: numpy.ndarray) -> None:
    if read_paint(mesh) is None:
        erase_paint(mesh)
        mesh.attributes.new(HEAT_PAINT, "FLOAT2", "POINT")
    mesh.attributes[HEAT_PAINT].data.foreach_set("vector", paint.astype(numpy.float32).ravel())
    mesh.update_tag()


def erase_paint(mesh: bpy.types.Mesh) -> None:
    attribute = mesh.attributes.get(HEAT_PAINT)
    if attribute is not None:
        mesh.attributes.remove(attribute)


def _goal(dab: Dab, places: numpy.ndarray) -> numpy.ndarray | float:
    if dab.witnesses is None:
        return dab.heat
    # In radii from the middle of the dab, where the squares of the distances keep their digits.
    places, others = (
        ((some - dab.centre) / dab.radius).astype(numpy.float32) for some in (places, dab.witnesses)
    )
    apart = (places**2).sum(axis=1)[:, None] + (others**2).sum(axis=1) - 2 * places @ others.T
    weight = 1 / (numpy.maximum(apart, 0) + _SOFT)
    return (weight @ dab.heat.astype(numpy.float32)) / weight.sum(axis=1)


def _reflected(dab: Dab, plane: Plane) -> Dab:
    facing = dab.facing.copy()
    facing[plane.axis] *= -1
    witnesses = None if dab.witnesses is None else _across(dab.witnesses, plane)
    return replace(dab, centre=_across(dab.centre, plane), facing=facing, witnesses=witnesses)


def _across(places: numpy.ndarray, plane: Plane) -> numpy.ndarray:
    places = places.copy()
    places[..., plane.axis] = 2 * plane.place - places[..., plane.axis]
    return places
