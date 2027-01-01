# The small circles that the user drew, like those round an elbow or a knee, as rings of edges in
# the finished quads. Rows go round a larger one by themselves.
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

import numpy

from ...services.polylines import Line
from ...services.surface_drawn import once, small_rings
from ...services.surface_topology import Walls, triangle_tree
from ..faults import faults
from ..measure import quad_side
from ..quad_mesh import QuadMesh
from ..shape import Shape, Surface
from .across import on_both_sides
from .forms import Forms
from .ground import Ground, tidy
from .insets import ring_on
from .squared import firm_vertices, rows_from, squared
from .wrong import Wrong

# In quads: a row has room to go round a circle with this radius, and how far a circle may be from
# where the one on the other side is reflected.
_ROOM, _SAME_PLACE = 3.0, 1.0
# A long ring leads rows along its sides, and what stands out inside one, like an ear, has no wall
# for a ring: its area beside that of a circle as long, and as a cosine how far any of its wall may
# face away.
_ROUND, _FACING = 0.7, 0.35
# How freely the vertices round the rings move in the end, by the rows from there on, and in how
# many rounds.
_FREE, _ROUNDS = numpy.array([1] * 8 + [0.85, 0.7, 0.55, 0.4, 0.25, 0.1, 0]), 400
# Where the wall inside is looked at: so many ways out from the middle, and so far.
_WAYS, _OUT = 12, (0.25, 0.5, 0.75)


@dataclass(frozen=True)
class _Ringed:
    mesh: QuadMesh
    # The vertices of the rings so far. They stay where they are.
    rings: numpy.ndarray

    @classmethod
    def tidied(cls, mesh: QuadMesh, *rings: numpy.ndarray) -> Self:
        used, vertices = numpy.unique(mesh.quads), numpy.concatenate(rings)
        left = vertices[numpy.isin(vertices, used)]
        return cls(tidy(mesh), numpy.searchsorted(used, left))

    def with_ring(self, circle: Line, ground: Ground) -> Self | None:
        laid = ring_on(self.mesh, circle, ground, self.rings)
        return None if laid is None else self.tidied(laid.mesh, self.rings, laid.ring)

    def with_ring_on_both_sides(self, circle: Line, ground: Ground) -> Self | None:
        # The one on the other side is its copy, where the quads there are the same.
        laid = ring_on(self.mesh, circle, ground, self.rings)
        both = None if laid is None else on_both_sides(self.mesh, laid, ground)
        if both is None:
            return None
        other = laid.ring + len(laid.mesh.points) - len(self.mesh.points)
        return self.tidied(both, self.rings, laid.ring, other)


def small_circles(
    lines: Sequence[Line], surface: Surface, count: int
) -> tuple[list[Line], list[Line]]:
    # Also the lines that are left. They are on both sides of a mirror already.
    if not any(line.closed for line in lines):
        return [], list(lines)
    walls = triangle_tree(surface.points, surface.triangles)
    quad = quad_side(surface.points, surface.triangles, count)
    round_ones = [line for line in lines if line.closed and _is_circle(line, walls, quad)]
    # Drawn on both sides of a mirror, one is there twice.
    single = once(round_ones)
    lines = [line for line in lines if _among(line, single) or not _among(line, round_ones)]
    small, _ = small_rings(lines, (), walls, quad)
    circles = [line for line in small if _among(line, single)]
    return circles, [line for line in lines if not _among(line, circles)]


def _among(line: Line, lines: Sequence[Line]) -> bool:
    return any(line is other for other in lines)


def _is_circle(line: Line, walls: Walls, quad: float) -> bool:
    points, middle = line.points[:-1], _middle(line)
    across = numpy.cross(points - middle, numpy.roll(points, -1, axis=0) - middle).sum(axis=0) / 2
    area, normals = numpy.linalg.norm(across), walls.nearest(points)[1]
    if line.length > math.tau * _ROOM * quad or 4 * math.pi * area < _ROUND * line.length**2:
        return False
    up = across / area * numpy.sign((normals @ across).mean())
    return bool((normals @ up).min() > _FACING) and _faces_up_inside(line, up, walls)


def _faces_up_inside(line: Line, up: numpy.ndarray, walls: Walls) -> bool:
    middle, radius = _middle(line), line.length / math.tau
    ways = line.points[numpy.linspace(0, len(line.points) - 1, _WAYS, endpoint=False).astype(int)]
    for share in _OUT:
        for start in (middle + share * (ways - middle) + radius * up).tolist():
            normal = walls.ray_cast(start, -up, 2 * radius)[1]
            # A ray that meets a corner of a triangle may go through.
            if normal is not None and normal.dot(up) < _FACING:
                return False
    return True


def circled(shape: Shape, mesh: QuadMesh) -> QuadMesh:
    # A circle without room for a ring, or whose ring leaves something wrong, is left out.
    if not shape.circles:
        return mesh
    ground, was = Ground(shape, Forms(shape.quad, shape.mirror, [])), faults(mesh)
    ringed = _Ringed(mesh, numpy.zeros(0, dtype=int))
    for circle, other in _with_other_sides(shape):
        after = _with_rings(ringed, circle, other, ground)
        if after is None:
            continue
        now = faults(after.mesh)
        if now.no_worse_than(was):
            ringed, was = after, now
    return _led_on(ringed, ground)


def _led_on(ringed: _Ringed, ground: Ground) -> QuadMesh:
    # The rows farther out come straight up to the rings, which stay as they are.
    mesh, rings = ringed.mesh, ringed.rings
    if not len(rings):
        return mesh
    free = _FREE[rows_from(mesh, rings, len(_FREE) - 1)]
    free[rings] = free[firm_vertices(mesh, ground)] = 0
    after = QuadMesh(squared(mesh, free, ground, _ROUNDS), mesh.quads)
    return after if Wrong.of(after, ground).no_worse_than(Wrong.of(mesh, ground)) else mesh


def _with_other_sides(shape: Shape) -> list[tuple[Line, Line | None]]:
    # Each circle with the one across the mirror, if that was drawn too.
    waiting, found = list(shape.circles), []
    while waiting:
        circle = waiting.pop(0)
        other = _across(circle, waiting, shape)
        found.append((circle, None if other is None else waiting.pop(other)))
    return found


def _across(circle: Line, others: list[Line], shape: Shape) -> int | None:
    if shape.mirror is None or not others:
        return None
    middles = numpy.array([_middle(other) for other in others])
    away = numpy.linalg.norm(middles - shape.mirrored(_middle(circle)), axis=1)
    nearest = int(away.argmin())
    return nearest if away[nearest] < _SAME_PLACE * shape.quad else None


def _middle(circle: Line) -> numpy.ndarray:
    return circle.points[:-1].mean(axis=0)


def _with_rings(
    ringed: _Ringed, circle: Line, other: Line | None, ground: Ground
) -> _Ringed | None:
    if other is None:
        return ringed.with_ring(circle, ground)
    for one in (circle, other):
        both = ringed.with_ring_on_both_sides(one, ground)
        if both is not None:
            return both
    after = ringed.with_ring(circle, ground)
    return None if after is None else after.with_ring(other, ground)
