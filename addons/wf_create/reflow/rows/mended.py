# Walls of a mesh that go through each other are taken apart: each one goes to its own place on the
# shape, what still crosses is pushed apart, and what no push gets apart is drawn even.
import numpy

from ...services.surface_topology import grown, neighbour_mean, quad_vertex_normals
from ..native import nearest_index
from ..quad_mesh import QuadMesh, edges_of
from .walls import Push, ShapeWalls, Walls

# In quads.
_REACH = 0.9
_ON_THE_SHAPE = 0.02
_FARTHEST = 0.45
_FARTHEST_FOR_ROOM = 0.15
# The share of how thick the shape is that two walls keep between them.
_THICKNESS_KEPT = 0.65

# Drawing even, in quads.
_AROUND = 12
_EVEN_REACH = 0.6
_EVEN_FARTHEST = 0.9
_TURNS = 3
_RINGS = (0, 1, 2, 3)
_TIMES = (1, 3, 8, 20)
_PULL = 0.6


def mended(
    mesh: QuadMesh, shape: ShapeWalls, quad: float, *, room: float = 0.0, enough: int = 0
) -> QuadMesh:
    # Never more crossings or folds than before. `room`: in quads, what thin walls want between
    # them. `enough`: with more crossings than this the caller has no use for the mesh.
    walls = Walls(mesh.quads)
    points = mesh.points
    crossed = walls.crossings(points)
    if not len(crossed) and not room:
        return mesh
    left = 0
    if len(crossed):
        points = _on_own_places(mesh, walls, crossed, shape, quad)
        points, left = walls.pushed_apart(points, None, Push(quad, _FARTHEST))
        if left:
            points = _drawn_even(QuadMesh(points, mesh.quads), shape, quad, enough)
            left = len(walls.crossings(points))
    if room:
        wanted = _room(QuadMesh(points, mesh.quads), shape, quad, room)
        apart, still = walls.pushed_apart(points, wanted, Push(quad, _FARTHEST_FOR_ROOM))
        if still <= left:
            points = apart
    return QuadMesh(points, mesh.quads)


def _on_own_places(
    mesh: QuadMesh, walls: Walls, crossed: numpy.ndarray, shape: ShapeWalls, quad: float
) -> numpy.ndarray:
    points, quads = mesh.points, mesh.quads
    places, _, distances = shape.facing(points, quad_vertex_normals(points, quads), _REACH * quad)
    going = grown(_corners_of(crossed, quads, len(points)), quads) & (
        distances > _ON_THE_SHAPE * quad
    )
    return walls.kept(points, numpy.where(going[:, None], places, points))


def _room(mesh: QuadMesh, shape: ShapeWalls, quad: float, room: float) -> numpy.ndarray:
    normals = quad_vertex_normals(mesh.points, mesh.quads)
    places, ways, distances = shape.facing(mesh.points, normals, _REACH * quad)
    # Where there is no place both come back as they were given.
    thickness = shape.thickness(places, ways, 2 * quad, 1e-4 * quad)
    return numpy.minimum(_THICKNESS_KEPT * thickness, room * quad) * (distances >= 0)


def _corners_of(crossed: numpy.ndarray, quads: numpy.ndarray, count: int) -> numpy.ndarray:
    chosen = numpy.zeros(count, dtype=bool)
    chosen[quads[crossed]] = True
    return chosen


def _drawn_even(mesh: QuadMesh, shape: ShapeWalls, quad: float, enough: int) -> numpy.ndarray:
    # Only what lies near a crossing takes part: the rest neither moves nor is met.
    points, quads = mesh.points, mesh.quads
    crossed = numpy.unique(quads[Walls(quads).crossings(points)])
    beside = points[crossed[nearest_index(points[crossed], points)]]
    near = numpy.linalg.norm(points - beside, axis=1) < _AROUND * quad
    part = quads[near[quads].any(axis=1)]
    used = numpy.unique(part)
    points = points.copy()
    points[used] = _even_part(
        QuadMesh(points[used], numpy.searchsorted(used, part)), shape, quad, enough
    )
    return points


def _even_part(mesh: QuadMesh, shape: ShapeWalls, quad: float, enough: int) -> numpy.ndarray:
    # Round each crossing in a wider and wider ring, for longer and longer, with or without the
    # places on the shape at the end: each place keeps the first way that has fewer crossings.
    points, quads, edges = mesh.points, mesh.quads, edges_of(mesh.quads)
    walls = Walls(quads)
    crossed = walls.crossings(points)
    for _ in range(_TURNS):
        before = len(crossed)
        for ring in _RINGS:
            chosen_from = quads, len(points)
            for times in _TIMES:
                chosen = grown(_corners_of(crossed, *chosen_from), quads, ring)
                even = _evened(points, chosen, edges, times)
                normals = quad_vertex_normals(even, quads)
                places, _, distances = shape.facing(even, normals, _EVEN_REACH * quad)
                on_shape = (chosen & (distances >= 0))[:, None]
                was = points
                for wanted in (numpy.where(on_shape, places, even), even):
                    away = numpy.linalg.norm(wanted - points, axis=1) > _EVEN_FARTHEST * quad
                    wanted = numpy.where(away[:, None], points, wanted)  # noqa: PLW2901
                    points = walls.better(points, wanted, quad)
                if (points != was).any():
                    crossed = walls.crossings(points)
                if not len(crossed):
                    return points
        if len(crossed) == before or len(crossed) > max(8 * enough, 0.5 * before, 24):
            break
    return points


def _evened(
    points: numpy.ndarray, chosen: numpy.ndarray, edges: numpy.ndarray, times: int
) -> numpy.ndarray:
    points = points.copy()
    for _ in range(times):
        mean = neighbour_mean(points, edges)[chosen]
        points[chosen] = (1 - _PULL) * points[chosen] + _PULL * mean
    return points
