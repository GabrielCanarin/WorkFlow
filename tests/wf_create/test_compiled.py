# The compiled libraries give the very numbers of the services without them.
import numpy
import pytest
from quad_doubles import needs_engine
from reflow_tubes import capsule, ring_at, shape_of
from surface_shapes import cube, cylinder, flat, ring
from test_surface_coarse import sheet

from wf_create.reflow.quad_mesh import QuadMesh
from wf_create.reflow.rows import lines
from wf_create.services import native, solid
from wf_create.services.polylines import point_tree
from wf_create.services.surface_clean import cleaned
from wf_create.services.surface_corners import Shape, strong_corners
from wf_create.services.surface_fit import fit_quads, folded_vertices
from wf_create.services.surface_flow import design_flow
from wf_create.services.surface_grid import Grid
from wf_create.services.surface_prep import reduced
from wf_create.services.surface_relief import without_relief
from wf_create.services.surface_topology import (
    Surface,
    corner_shape,
    face_normals,
    neighbour_mean,
    quad_vertex_normals,
    triangle_tree,
    vertex_sum,
)

pytestmark = [pytest.mark.blender, needs_engine]


@pytest.fixture
def both(monkeypatch):
    def made(work) -> tuple:
        assert native.LIBRARY is not None
        assert solid.LIBRARY is not None
        compiled = work()
        with monkeypatch.context() as patch:
            patch.setattr(native, "LIBRARY", None)
            patch.setattr(solid, "LIBRARY", None)
            return compiled, work()

    return made


def dented(points: numpy.ndarray) -> numpy.ndarray:
    # No two places alike, so that every tie is a real one.
    return points + 0.02 * numpy.sin(7 * points[:, [1, 2, 0]] + points)


def test_nearest_places_on_a_surface_are_the_same(both):
    surface = ring(24, 12)
    places = numpy.random.default_rng(1).uniform(-1.5, 1.5, (300, 3))
    facing = numpy.tile((0.0, 0.0, 1.0), (300, 1))

    def work() -> list[numpy.ndarray]:
        walls = triangle_tree(surface.points, surface.triangles)
        return [*walls.nearest(places), *walls.nearest(places, facing, 0.5)]

    for one, other in zip(*both(work), strict=True):
        assert (one == other).all()


def test_nearest_points_are_the_same(both):
    points = numpy.random.default_rng(1).uniform(-1, 1, (500, 3))

    (one, near), (other, far) = both(lambda: point_tree(points).nearest(points[::7] + 0.01))

    assert (one == other).all()
    assert (near == far).all()


def test_sums_over_the_vertices_are_the_same(both):
    points, quads = sheet(12, 12)
    points = dented(points)
    pairs = Grid.of(quads, len(points)).pairs

    def work() -> list[numpy.ndarray]:
        return [
            vertex_sum(len(points), quads.ravel(), points[quads].reshape(-1, 3)),
            neighbour_mean(points, pairs),
            quad_vertex_normals(points, quads),
            folded_vertices(points, quads),
            *corner_shape(points[quads]),
        ]

    for one, other in zip(*both(work), strict=True):
        assert (one == other).all()


def test_fitted_quads_are_the_same(both):
    points, quads = sheet(12, 12)
    walls = dented(flat(40, 40)[0] * (12 / 40, 12 / 40, 1))

    def work() -> numpy.ndarray:
        return fit_quads(points, quads, triangle_tree(walls, flat(40, 40)[1]))

    one, other = both(work)
    assert (one == other).all()


def test_the_flow_and_the_corners_are_the_same(both):
    box = cube(16)
    points = dented(box.points)

    def work() -> list[numpy.ndarray]:
        flow = design_flow(points, box.triangles, 900, 600)
        corners = strong_corners(Shape(Surface.of(points, box.triangles)), 0.15)
        return [flow.points, flow.sharp, flow.directions, *(line.points for line in corners)]

    one, other = both(work)
    assert len(one) == len(other)
    assert all((first == second).all() for first, second in zip(one, other, strict=True))


def test_fewer_triangles_are_the_same(both, clean_scene):
    surface = cylinder()
    points = dented(surface.points)

    one, other = both(lambda: reduced(points, surface.triangles, 1_500, clean_scene))

    assert (one[0] == other[0]).all()
    assert (one[1] == other[1]).all()


def test_fewer_triangles_are_the_same_with_any_number_of_threads(monkeypatch):
    # Large enough to be shared among them.
    large = ring(200, 120)

    def with_threads(count: int):
        monkeypatch.setattr(solid, "_THREADS", count)
        return solid.decimated(large.points, large.triangles, 0.1)

    alone, together = with_threads(1), with_threads(4)

    assert len(alone[1]) == 4800
    for one, other in zip(alone, together, strict=True):
        assert one.tobytes() == other.tobytes()


def test_rows_on_guides_are_the_same_with_any_number_of_threads(monkeypatch):
    # On Windows a new thread rounds powers and exponentials in another way unless it is told.
    tube = capsule()
    shape = shape_of(tube, (ring_at(6.3), ring_at(12.4)))
    rough = tube.points + numpy.random.default_rng(0).normal(0, 0.12, tube.points.shape)

    def with_threads(count: int) -> QuadMesh:
        monkeypatch.setattr(lines, "THREADS", count)
        return lines.with_lines(shape, QuadMesh(rough, tube.quads))

    alone, together = with_threads(1), with_threads(8)

    assert alone.points.tobytes() != rough.tobytes()
    assert together.points.tobytes() == alone.points.tobytes()
    assert together.quads.tobytes() == alone.quads.tobytes()


def test_the_clean_surface_is_the_same(both, clean_scene):
    surface = ring(40, 20)
    points = dented(surface.points)

    def work() -> list[numpy.ndarray]:
        found, triangles = cleaned(points, surface.triangles, 0.2, clean_scene)
        calm = without_relief(Surface.of(found, triangles), 0.2)
        return [found, triangles, calm.points, face_normals(found, triangles)[0]]

    for one, other in zip(*both(work), strict=True):
        assert (one == other).all()
