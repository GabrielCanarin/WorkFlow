# The finish: one solve for everything that only moves the vertices, both sides at once. Rows,
# quads, widths, guides, the surface, the shape and the other side are all part of it.
from dataclasses import dataclass

import numpy

from ...services.surface_grid import Grid
from ...services.surface_topology import grown, quad_vertex_normals, vertex_sum
from ..native import folded_points
from ..quad_mesh import QuadMesh, median_edge
from ..shape import Shape
from .followed import followed, on_both_sides
from .held import with_hems
from .made_mesh import without_loose
from .mended import mended
from .plates import plates_apart
from .solve import Solve
from .twins import Twins, twins_of, with_better_side
from .uncrumpled import uncrumpled
from .walls import Walls
from .widths import wanted_widths

_TURNS = 20
# Before the two sides are compared: enough to judge the quads and not where the engine left them.
_FEW_TURNS = 8
_ON_SHAPE = 0.5
_ON_SHAPE_ROUNDS, _OPEN_ROUNDS = 30, 60
# In quads: what two thin walls keep between them at the end.
_ROOM = 0.2


@dataclass(frozen=True)
class Wishes:
    # How much straight rows and the guides weigh, and whether the rows beside a guide get thinner.
    straight: float
    guides: float
    thin_rows: bool
    room: float


_EASED = Wishes(straight=2.2, guides=5, thin_rows=False, room=0)
_FINISHED = Wishes(straight=3, guides=9, thin_rows=True, room=_ROOM)


def eased(shape: Shape, mesh: QuadMesh) -> QuadMesh:
    # Before the rows are laid again: without it good rows look bad. A patch that was laid in two
    # ways on the two sides becomes the better one on both.
    mesh = without_loose(mesh)
    quad = median_edge(mesh)
    twins = twins_of(mesh, shape, quad)
    if shape.mirror is not None and (twins.quads < 0).any():
        moved = _moved(shape, mesh, twins, _Pass(_EASED, quad, _FEW_TURNS))
        mesh = with_better_side(moved, twins, shape)
        if mesh is not moved:
            twins = twins_of(mesh, shape, quad)
    return _in_shape(shape, mesh, twins, _Pass(_EASED, quad, _TURNS))


def finished(shape: Shape, mesh: QuadMesh, part_of: float | None = None) -> QuadMesh:
    # The last time. `part_of`: the quads are a part of a mesh whose edges are so long.
    mesh = without_loose(mesh)
    quad = part_of or median_edge(mesh)
    twins = twins_of(mesh, shape, quad)
    return _in_shape(shape, mesh, twins, _Pass(_FINISHED, quad, _TURNS, part_of is not None))


@dataclass(frozen=True)
class _Pass:
    wishes: Wishes
    quad: float
    turns: int
    part: bool = False


def _in_shape(shape: Shape, mesh: QuadMesh, twins: Twins, how: _Pass) -> QuadMesh:
    moved = _moved(shape, mesh, twins, how)
    walls = Walls(mesh.quads)
    points = walls.kept(moved.points, plates_apart(moved), twins.vertices)
    surface = shape.points, shape.triangles
    return uncrumpled(QuadMesh(points, mesh.quads), mesh.points, surface, how.quad)


def _moved(shape: Shape, mesh: QuadMesh, twins: Twins, how: _Pass) -> QuadMesh:
    grid, quad = Grid.of(mesh.quads, len(mesh.points)), how.quad
    guides = followed(shape, mesh, quad)
    guides = on_both_sides(guides, shape, mesh, twins.vertices, quad)
    thin_beside = guides if how.wishes.thin_rows else None
    solve = Solve(shape, mesh, grid, twins.vertices, quad)
    # The border of a part runs over the shape.
    held = guides if how.part else with_hems(guides, shape.hems, mesh, quad, twins.vertices)
    solve.follow(held, how.wishes.guides)
    widths = wanted_widths(mesh.points, grid, quad, thin_beside, shape.sizes)
    solve.want(widths, how.wishes.straight)
    if how.part:
        solve.reach_no_farther()
    points = solve.solved(how.turns)
    points = _on_shape(shape, QuadMesh(points, mesh.quads), twins.vertices, quad)
    points = _opened(QuadMesh(points, mesh.quads), grid)
    return mended(QuadMesh(points, mesh.quads), shape.walls, quad, room=how.wishes.room)


def _on_shape(shape: Shape, mesh: QuadMesh, mates: numpy.ndarray, quad: float) -> numpy.ndarray:
    points, quads = mesh.points, mesh.quads
    normals = quad_vertex_normals(points, quads)
    places, _, away = shape.walls.facing(points, normals, _ON_SHAPE * quad)
    placed = numpy.where((away >= 0)[:, None], places, points)
    folded = folded_points(mesh)
    for _ in range(_ON_SHAPE_ROUNDS):
        fold = folded_points(QuadMesh(placed, quads)) & ~folded
        if not fold.any():
            break
        placed[fold] = points[fold]
    return Walls(quads).kept(points, placed, mates)


def _opened(mesh: QuadMesh, grid: Grid) -> numpy.ndarray:
    # What was folded from the start opens by going to the middle of its neighbours.
    points = mesh.points.copy()
    degree = numpy.maximum(grid.valence, 1)[:, None]
    first, second = grid.pairs.T
    count = len(points)
    for turn in range(_OPEN_ROUNDS):
        folded = folded_points(QuadMesh(points, mesh.quads))
        if not folded.any():
            break
        folded = grown(folded, grid.pairs, 1 + turn // 10)
        around = vertex_sum(count, first, points[second])
        around += vertex_sum(count, second, points[first])
        points[folded] = (0.5 * points + 0.5 * around / degree)[folded]
    return points
