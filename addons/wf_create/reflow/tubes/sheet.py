# A mesh of quads with what is asked of it again and again while bands of it are laid anew.
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy

from ...services.surface_grid import Grid
from ...services.surface_topology import connected_labels, quad_across, vertex_sum
from ..quad_mesh import QuadMesh
from ..vectors import soft_unit


@dataclass(frozen=True)
class Sheet:
    mesh: QuadMesh

    @cached_property
    def grid(self) -> Grid:
        return Grid.of(self.mesh.quads, len(self.mesh.points))

    @cached_property
    def beside(self) -> numpy.ndarray:
        # The quad across each side of every quad, -1 where there is none.
        return self.grid.across.reshape(-1, 4) // 4

    @cached_property
    def middles(self) -> numpy.ndarray:
        return self.mesh.points[self.mesh.quads].mean(axis=1)

    @cached_property
    def ways(self) -> numpy.ndarray:
        # The way each quad faces.
        return soft_unit(quad_across(self.mesh.points[self.mesh.quads]))

    @cached_property
    def corner_ways(self) -> numpy.ndarray:
        # Each quad counts as much as the next one, however large it is.
        quads = self.mesh.quads
        ways = numpy.tile(self.ways, (4, 1))
        return soft_unit(vertex_sum(len(self.mesh.points), quads.T.ravel(), ways))

    def around(self, quads: numpy.ndarray, allowed: numpy.ndarray) -> numpy.ndarray:
        # The quads beside these that are allowed, one as often as it is beside one.
        beside = self.beside[quads].ravel()
        beside = beside[beside >= 0]
        return beside[allowed[beside]]

    def patches(self, chosen: numpy.ndarray) -> numpy.ndarray:
        # A number for each patch of chosen quads: the first quad in it.
        first = numpy.repeat(numpy.arange(len(self.beside)), 4)
        second = self.beside.ravel()
        linked = chosen[first] & (second >= 0) & chosen[second]
        return connected_labels(len(chosen), first[linked], second[linked])

    def parted(self, rows: Iterable[Sequence[int]]) -> numpy.ndarray:
        # The same number for all quads that hang together without going over one of these closed
        # rows of vertices.
        grid = self.grid
        cut = numpy.zeros(len(grid.pairs), dtype=bool)
        cut[self.edges_along(rows)] = True
        first = numpy.arange(self.beside.size)
        linked = (grid.across >= 0) & ~cut[grid.edge.ravel()]
        first = first[linked]
        return connected_labels(len(self.beside), first // 4, grid.across[first] // 4)

    def edges_along(self, rows: Iterable[Sequence[int]]) -> numpy.ndarray:
        # The numbers of the edges between the vertices of closed rows.
        ends = [numpy.stack((row, numpy.roll(row, -1)), axis=1) for row in rows]
        ends = numpy.sort(numpy.concatenate(ends), axis=1)
        count, pairs = len(self.mesh.points), self.grid.pairs
        keys, wanted = (each[:, 0] * count + each[:, 1] for each in (pairs, ends))
        found = numpy.searchsorted(keys, wanted).clip(max=len(keys) - 1)
        return found[keys[found] == wanted]
