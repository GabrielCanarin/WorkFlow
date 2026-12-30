from dataclasses import replace

import numpy
import pytest
from quad_doubles import needs_engine
from reflow_posts import QUAD, is_closed, part_of, tube_of_net
from reflow_wires import BALL, quad_ball

from wf_create.reflow.quad_mesh import QuadMesh
from wf_create.reflow.tubes.even_tubes import with_even_tubes
from wf_create.reflow.tubes.lay import faults_of
from wf_create.reflow.tubes.ring_net import Ending, ring_net
from wf_create.reflow.tubes.sheet import Sheet

pytestmark = [pytest.mark.blender, needs_engine]

COLUMNS, LONG = 20, 24
RADIUS = COLUMNS * QUAD / 2 / numpy.pi


def tube(columns: int = COLUMNS, rings: int = LONG, endings=()) -> QuadMesh:
    net = ring_net(columns, rings, endings)
    sleeve = tube_of_net(net, numpy.linspace(0, LONG * QUAD, rings + 1), RADIUS)
    return beside_ball(sleeve, 27 * columns // COLUMNS)


def pinched_tube() -> QuadMesh:
    # As many columns at both ends and fewer halfway.
    net = ring_net(COLUMNS, LONG // 2, [Ending(6, 0.1, 1)])
    lower = tube_of_net(net, numpy.arange(LONG // 2 + 1) * QUAD, RADIUS)
    count, top = len(lower.points), LONG * QUAD
    in_middle = numpy.isclose(lower.points[:, 2], top / 2)
    quads = lower.quads[~in_middle[lower.quads].all(axis=1)]
    above = numpy.where(in_middle, numpy.arange(count), numpy.arange(count) + count)
    upper = lower.points * (1, 1, -1) + (0, 0, top)
    used, numbers = numpy.unique((quads, above[quads[:, ::-1]]), return_inverse=True)
    points = numpy.concatenate((lower.points, upper))[used]
    return beside_ball(QuadMesh(points, numbers.reshape(-1, 4)))


def beside_ball(sleeve: QuadMesh, side: int = 27) -> QuadMesh:
    # The ball has most of the quads.
    ball = quad_ball(side)
    points = ball.points / BALL * 5 + (10, 0, 0)
    quads = numpy.concatenate((sleeve.quads, ball.quads + len(sleeve.points)))
    return QuadMesh(numpy.concatenate((sleeve.points, points)), quads)


def irregular_in_tube(mesh: QuadMesh) -> int:
    x, y, height = mesh.points.T
    inside = (numpy.hypot(x, y) < 2) & (height > 0.1) & (height < LONG * QUAD - 0.1)
    return int((Sheet(mesh).grid.valence[inside] != 4).sum())


@pytest.fixture(scope="module")
def part():
    return part_of(tube(4 * COLUMNS, 4 * LONG))


def test_with_even_tubes_ends_all_spare_columns_in_one_place(part):
    mesh = tube(endings=[Ending(6, 0.1, 1), Ending(14, 0.6, 1)])

    after = with_even_tubes(part, mesh)

    assert irregular_in_tube(mesh) == 4
    assert irregular_in_tube(after) == 2
    assert is_closed(after)
    assert faults_of(after) <= faults_of(mesh)


def test_with_even_tubes_lays_a_run_that_is_shorter_than_a_quad(part):
    mesh = pinched_tube()

    after = with_even_tubes(replace(part, quad=40 * QUAD), mesh)

    assert is_closed(after)
    assert faults_of(after) <= faults_of(mesh)


def test_with_even_tubes_leaves_an_even_tube(part):
    mesh = tube(endings=[Ending(6, 0.1, 2)])

    assert with_even_tubes(part, mesh) is mesh


def test_with_even_tubes_keeps_a_knob_on_a_tube(part):
    mesh = tube(endings=[Ending(6, 0.1, 1), Ending(14, 0.6, 1)])
    x, _, height = mesh.points.T
    on_knob = (numpy.abs(height - 10 * QUAD) < 0.6 * QUAD) & (x > 0.95 * RADIUS) & (x < 2)
    mesh.points[on_knob] += (1.5 * QUAD, 0, 0)

    after = with_even_tubes(part, mesh)

    kept = {tuple(point) for point in after.points.tolist()}
    assert on_knob.any()
    assert all(tuple(point) in kept for point in mesh.points[on_knob].tolist())
