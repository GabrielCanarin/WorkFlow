# Balls with wires and pegs on them, one solid each, for the tubes that are taken off a shape.
import bpy
import numpy

from wf_create.reflow.quad_mesh import QuadMesh
from wf_create.reflow.tubes.centre_line import across, carried, evenly_spaced, ways_ahead
from wf_create.reflow.tubes.wires import SPACING, Tube
from wf_create.services.solid import Mesh
from wf_create.services.surface_topology import halves
from wf_create.services.surface_voxels import grown_and_shrunk

BALL, WIRE, RING = 5.0, 1.0, 9.0
QUAD = 1.25
# The middle of the ring: it runs through the ball.
_RING_MIDDLE = numpy.array([0, 0, RING - 2])


def bent(line: numpy.ndarray, radii: numpy.ndarray, columns: int = 24) -> Mesh:
    # Rings of triangles round a line; where the radius is zero they end in a point.
    ways = ways_ahead(line)
    first = carried(ways, across(ways[0]))
    second = numpy.cross(ways, first)
    angles = numpy.arange(columns) * 2 * numpy.pi / columns
    outwards = (
        numpy.cos(angles)[:, None] * first[:, None] + numpy.sin(angles)[:, None] * second[:, None]
    )
    points = (line[:, None] + radii[:, None, None] * outwards).reshape(-1, 3)
    numbers = numpy.arange(len(points)).reshape(-1, columns)
    beside = numpy.roll(numbers, -1, axis=1)
    quads = numpy.stack((numbers[:-1], beside[:-1], beside[1:], numbers[1:]), axis=2)
    return points, halves(quads.reshape(-1, 4))


def ball(radius: float = BALL) -> Mesh:
    turn = numpy.linspace(0, numpy.pi, 40)
    height = -radius * numpy.cos(turn)
    return bent(numpy.stack((0 * turn, 0 * turn, height), axis=1), radius * numpy.sin(turn), 80)


def ring() -> Mesh:
    turn = numpy.linspace(0, 2 * numpy.pi, 200)
    line = RING * numpy.stack((numpy.sin(turn), 0 * turn, -numpy.cos(turn)), axis=1)
    return bent(line + _RING_MIDDLE, numpy.full(len(turn), WIRE))


def rod(start: float, end: float, radius: float = WIRE) -> Mesh:
    # Along x, with a round tip at both ends.
    turn = numpy.linspace(0, numpy.pi / 2, 12)
    along = numpy.concatenate(
        (
            start + radius * (1 - numpy.cos(turn)),
            numpy.linspace(start + radius, end - radius, 60)[1:-1],
            end - radius * (1 - numpy.sin(turn)),
        )
    )
    radii = numpy.concatenate((radius * numpy.sin(turn), numpy.full(58, radius)))
    radii = numpy.concatenate((radii, radius * numpy.cos(turn)))
    return bent(numpy.stack((along, 0 * along, 0 * along), axis=1), radii)


def united(*meshes: Mesh, voxel: float = 0.2) -> Mesh:
    # The skin of all of them together, closed.
    first = numpy.cumsum([0, *(len(points) for points, _ in meshes)])
    points = numpy.concatenate([points for points, _ in meshes])
    triangles = [faces + start for (_, faces), start in zip(meshes, first, strict=False)]
    triangles = numpy.concatenate(triangles)
    scene = bpy.data.scenes[0]
    points, quads = grown_and_shrunk(points, triangles, voxel, [], scene)
    return points.astype(float), halves(quads)


def ball_with_ring() -> Mesh:
    return united(ball(), ring())


def count_for(mesh: Mesh, quad: float = QUAD) -> int:
    points, triangles = mesh
    a, b, c = (points[corner] for corner in triangles.T)
    return round(numpy.linalg.norm(numpy.cross(b - a, c - a), axis=1).sum() / 2 / quad**2)


def round_tube(line: numpy.ndarray, tip: numpy.ndarray | None = None) -> Tube:
    # As it is read from the walls of a wire: with a tip its last end is free.
    points = evenly_spaced(line, SPACING * WIRE)
    ways = ways_ahead(points)
    first = carried(ways, across(ways[0]))
    ovals = numpy.tile([WIRE, 0.0, 0.0], (len(points), 1))
    return Tube(points, first, numpy.cross(ways, first), ovals, WIRE, WIRE, (None, tip))


def straight_tube(start: float, end: float) -> Tube:
    # Along x, from the middle of the ball outwards.
    tip = numpy.array([end + WIRE, 0, 0])
    return round_tube(numpy.array([[start, 0, 0], [end, 0, 0]], dtype=float), tip)


def quad_ball(side: int = 8) -> QuadMesh:
    # A cube of so many quads along each edge, blown up.
    points, quads = [], []
    steps = numpy.arange(side + 1)
    first, second = (grid.ravel() for grid in numpy.meshgrid(steps, steps, indexing="ij"))
    corner = numpy.flatnonzero((first < side) & (second < side))
    for axis in range(3):
        for way in (0, side):
            face = numpy.empty((len(first), 3), dtype=int)
            face[:, axis], face[:, axis - 2], face[:, axis - 1] = way, first, second
            quad = corner[:, None] + (0, side + 1, side + 2, 1)
            quads.append((quad if way else quad[:, ::-1]) + len(points) * len(first))
            points.append(face)
    lattice, same = numpy.unique(numpy.concatenate(points), axis=0, return_inverse=True)
    middle = lattice / side * 2 - 1
    out = BALL * middle / numpy.linalg.norm(middle, axis=1)[:, None]
    return QuadMesh(out, same.reshape(-1)[numpy.concatenate(quads)])
