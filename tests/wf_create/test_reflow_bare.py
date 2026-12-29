import bpy
import numpy
import pytest
from quad_doubles import needs_engine
from reflow_wires import BALL, RING, WIRE, ball, ball_with_ring, count_for, ring, united

from wf_create.reflow.tubes.bare import Bare, without_tubes
from wf_create.reflow.tubes.skin import Solid, skin_without
from wf_create.services.solid import Mesh
from wf_create.services.surface_topology import counted_edges

pytestmark = [pytest.mark.blender, needs_engine]


def bare_of(mesh: Mesh) -> Bare | None:
    return without_tubes(mesh, mesh, count_for(mesh), bpy.data.scenes[0])


@pytest.fixture(scope="module")
def bare_ball() -> Bare:
    return bare_of(ball_with_ring())


def from_ball(points: numpy.ndarray) -> numpy.ndarray:
    return numpy.abs(numpy.linalg.norm(points, axis=1) - BALL)


def test_without_tubes_closes_the_body(bare_ball: Bare):
    points, triangles = bare_ball.skin

    assert len(bare_ball.tubes) == 1
    assert (counted_edges(triangles)[1] == 2).all()
    assert from_ball(points).max() < WIRE
    assert numpy.median(from_ball(points)) < 0.05 * WIRE


def test_without_tubes_gives_the_body_with_and_without_relief(bare_ball: Bare):
    assert len(bare_ball.points) == len(bare_ball.plain) == bare_ball.triangles.max() + 1
    assert len(bare_ball.triangles) <= 80_000
    assert from_ball(bare_ball.points).max() < WIRE


def test_without_tubes_of_a_ball_gives_nothing():
    assert bare_of(united(ball())) is None


def test_without_tubes_of_a_shape_made_of_tubes_gives_nothing():
    assert bare_of(united(ring())) is None


def test_without_tubes_of_an_open_shape_gives_nothing():
    points, triangles = ball_with_ring()

    assert bare_of((points, triangles[1:])) is None


def test_skin_without_too_many_cells_raises_memory_error():
    points, triangles = united(ball())
    solid = Solid(points, triangles, numpy.ones(len(triangles), dtype=bool))

    with pytest.raises(MemoryError):
        skin_without(solid, (points, triangles), numpy.array([[0, 0, BALL, WIRE]]), 1e-4, WIRE)


def test_skin_without_tubes_beside_the_solid_stays_closed():
    points, triangles = united(ball())
    solid = Solid(points, triangles, numpy.ones(len(triangles), dtype=bool))
    far = numpy.array([[0, 0, RING + BALL, WIRE], [0, -3 * RING, 0, WIRE]])

    _, quads = skin_without(solid, (points, triangles), far, 0.2, WIRE)

    assert (counted_edges(quads)[1] == 2).all()
