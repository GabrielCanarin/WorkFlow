import numpy
import pytest
from quad_doubles import needs_engine
from reflow_wires import BALL, QUAD, WIRE, ball, quad_ball, round_tube, straight_tube

from wf_create.reflow.quad_mesh import QuadMesh
from wf_create.reflow.tubes.join import joined
from wf_create.reflow.tubes.lay import LaidTube, laid_tubes

pytestmark = [pytest.mark.blender, needs_engine]


def moved(tube: LaidTube, way: float) -> LaidTube:
    mesh = QuadMesh(tube.mesh.points + numpy.array([way, 0, 0]), tube.mesh.quads)
    return LaidTube(mesh, tube.rings, tube.columns)


def tube_from(start: float, end: float) -> LaidTube:
    # A tube laid into a ball, moved until it starts there.
    (tube,) = laid_tubes(*ball(), [straight_tube(0, end)], QUAD)
    return moved(tube, start - tube.mesh.points[:, 0].min())


def ends_of(tube: LaidTube) -> tuple[float, float]:
    body = quad_ball()

    both = joined(body, [tube], QUAD)

    along = both.mesh.points[len(body.points) :, 0]
    return along.min(), along.max()


def test_joined_leaves_a_tube_that_reaches_into_the_body():
    assert ends_of(tube_from(4, 30))[0] == 4


def test_joined_leads_an_end_that_stops_short_on_into_the_body():
    tube = tube_from(BALL + 0.5, 30)

    start, _ = ends_of(tube)

    assert numpy.hypot(start, WIRE) < BALL


def test_joined_leaves_an_end_far_from_the_body():
    assert ends_of(tube_from(3 * BALL, 30))[0] == 3 * BALL


def test_joined_leads_only_the_nearer_end_of_a_short_peg():
    peg = tube_from(BALL + 0.5, 9)

    start, end = ends_of(peg)

    assert numpy.hypot(start, WIRE) < BALL
    assert end == peg.mesh.points[:, 0].max()


def test_joined_numbers_the_tubes_and_leaves_the_body_as_it_was():
    body, tubes = quad_ball(), [tube_from(4, 30), tube_from(4, 20)]

    both = joined(body, tubes, QUAD)

    count = len(body.quads)
    assert (both.mesh.points[: len(body.points)] == body.points).all()
    assert (both.mesh.quads[:count] == body.quads).all()
    assert numpy.bincount(both.tubes).tolist() == [count, *(len(t.mesh.quads) for t in tubes)]
    assert (body.points[body.quads[0]] == both.mesh.points[both.mesh.quads[0]]).all()


def test_joined_moves_whole_ends_of_a_loop_whose_ends_lie_side_by_side():
    turn = numpy.linspace(0, numpy.pi, 200)
    height = -1.4 * numpy.cos(turn) - numpy.sin(2 * turn)
    loop = numpy.stack((3 + 12 * numpy.sin(turn), 0 * turn, height), axis=1)
    (tube,) = laid_tubes(*ball(), [round_tube(loop)], QUAD)
    tube, body = moved(tube, 1.0), quad_ball()

    both = joined(body, [tube], QUAD)

    moved_by = both.mesh.points[len(body.points) :] - tube.mesh.points
    for end, _ in tube.ends():
        assert numpy.ptp(moved_by[end], axis=0).max() < 1e-9
        assert numpy.linalg.norm(moved_by[end[0]]) > 0
