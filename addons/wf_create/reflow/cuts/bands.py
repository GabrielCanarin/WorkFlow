# A narrow strip between two cuts, like a belt: its quads are a few rings between the vertices that
# the parts on both sides have there.
from collections.abc import Sequence
from dataclasses import dataclass

import numpy

from ...core.mirror import Plane
from ...services.polylines import Line, farthest_apart, point_tree
from ...services.surface_gaps import border_loops
from ...services.surface_topology import Walls, counted_edges, quad_across, triangle_tree
from ..quad_mesh import QuadMesh

# In quads: a strip higher than this has rows of its own.
HIGH = 5.0


@dataclass(frozen=True)
class Band:
    walls: Walls
    # How many quads there are from one cut to the other.
    rows: int
    quad: float
    mirror: Plane | None = None


def band_between(
    points: numpy.ndarray,
    triangles: numpy.ndarray,
    lines: Sequence[Line],
    quad: float,
    mirror: Plane | None,
) -> Band | None:
    # lines: the cuts around the strip.
    if len(lines) != 2 or not all(line.closed for line in lines):
        return None
    away = farthest_apart(*lines)
    if away > HIGH * quad or not _is_ring(triangles):
        return None
    first, second = (line.points for line in lines)
    beside = point_tree(numpy.concatenate((first, second))).nearest(points[triangles].mean(axis=1))[
        1
    ]
    if beside.max() > away / 2 + quad:
        # Something sticks out of it.
        return None
    height = float(point_tree(first).nearest(second)[1].mean())
    return Band(triangle_tree(points, triangles), max(1, round(height / quad)), quad, mirror)


def _is_ring(triangles: numpy.ndarray) -> bool:
    edges = counted_edges(triangles)[0]
    characteristic = len(numpy.unique(triangles)) - len(edges) + len(triangles)
    return characteristic == 0 and len(border_loops(triangles)) == 2


def laid(band: Band, first: numpy.ndarray, second: numpy.ndarray) -> QuadMesh:
    # first, second: the vertices on both cuts, one across from the other.
    count, rows = len(first), band.rows
    share = numpy.linspace(0, 1, rows + 1)[:, None, None]
    points = (first * (1 - share) + second * share).reshape(-1, 3)
    inside = slice(count, rows * count)
    points[inside] = band.walls.nearest(points[inside])[0]
    here = numpy.arange(rows * count)
    after = here - here % count + (here + 1) % count
    quads = numpy.stack((here, after, after + count, here + count), axis=1)
    return facing_outwards(QuadMesh(points, quads), band.walls)


def facing_outwards(mesh: QuadMesh, walls: Walls) -> QuadMesh:
    # Quads that all run one way round, turned to face as the surface does.
    corners = mesh.points[mesh.quads]
    facing = walls.nearest(corners.mean(axis=1))[1]
    outwards = (quad_across(corners) * facing).sum() > 0
    return mesh if outwards else QuadMesh(mesh.points, mesh.quads[:, ::-1])
