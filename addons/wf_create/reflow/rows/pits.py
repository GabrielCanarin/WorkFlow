# Hollows whose mouth is thinner than the quads need and that have far more wall than mouth: each is
# closed at its mouth.
import numpy
from mathutils.bvhtree import BVHTree

from ...services.surface_topology import quad_across
from ..quad_mesh import QuadMesh, torn_edges
from ..vectors import soft_unit
from .discs import Disc, DiscLimits, discs
from .ring_grid import ring_grid

_MOST_PITS = 20
_PITS = DiscLimits(
    rounds=9,
    most_quads=150,
    longest_rim=1 << 30,
    fewest_in_rim=4,
    most_in_rim=12,
    surplus=1.8,
    widest_mouth=10,
    wall_share=0.7,
)
# In quads: a wall this near looks at the other side of a hollow, not out of the shape.
_ACROSS = 6
_OFF_THE_WALL = 0.03


def without_pits(
    mesh: QuadMesh, inside: numpy.ndarray, quad: float
) -> tuple[QuadMesh, list[numpy.ndarray]]:
    # Only pits whose mouth is `inside`. Also the corners of the walls that were taken out.
    gone: list[numpy.ndarray] = []
    refused: set[frozenset[int]] = set()
    inside = inside.copy()
    while len(gone) < _MOST_PITS:
        walls = _facing_walls(mesh, quad)
        for pit in discs(mesh, inside, quad, _PITS, walls):
            if frozenset(pit.rim) in refused:
                continue
            closed = _closed(mesh, pit, quad)
            if closed is not None:
                break
            refused.add(frozenset(pit.rim))
        else:
            break
        gone.append(mesh.points[mesh.quads[pit.quads]])
        inside = numpy.append(inside, numpy.zeros(len(closed.points) - len(inside), dtype=bool))
        inside[pit.rim] = True
        mesh = closed
    return mesh, gone


def _facing_walls(mesh: QuadMesh, quad: float) -> numpy.ndarray:
    corners = mesh.points[mesh.quads]
    normals = soft_unit(quad_across(corners))
    tree = BVHTree.FromPolygons(mesh.points.tolist(), mesh.quads.tolist())
    starts = corners.mean(axis=1) + _OFF_THE_WALL * quad * normals
    hits = (
        tree.ray_cast(start, normal, _ACROSS * quad)[0]
        for start, normal in zip(starts.tolist(), normals.tolist(), strict=True)
    )
    return numpy.array([hit is not None for hit in hits], dtype=bool)


def _closed(mesh: QuadMesh, pit: Disc, quad: float) -> QuadMesh | None:
    quads = numpy.delete(mesh.quads, pit.quads, axis=0)
    grid = ring_grid(mesh.points[pit.rim], quad, joined_places(quads, pit.rim))
    if grid is None:
        return None
    closed = QuadMesh(
        numpy.concatenate((mesh.points, grid.inside)),
        numpy.concatenate((quads, grid.named(pit.rim, len(mesh.points)))),
    )
    # Two mouths that share a corner cannot be capped one by one.
    return None if torn_edges(closed) > torn_edges(mesh) else closed


def joined_places(quads: numpy.ndarray, ring: list[int]) -> set[tuple[int, int]]:
    # The places of a ring that an edge of these quads joins, both ways round.
    place = {vertex: at for at, vertex in enumerate(ring)}
    ends = numpy.stack((quads, numpy.roll(quads, -1, axis=1)), axis=2).reshape(-1, 2)
    ends = ends[numpy.isin(ends, ring).all(axis=1)]
    pairs = {(place[one], place[other]) for one, other in ends.tolist()}
    return pairs | {(other, one) for one, other in pairs}
