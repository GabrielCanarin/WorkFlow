import numpy
import pytest
from quad_doubles import needs_engine
from reflow_tubes import ROWS, capsule, cube, moved, together

from wf_create.reflow.quad_mesh import QuadMesh
from wf_create.reflow.rows.kept_surface import KeptSurface

pytestmark = [pytest.mark.blender, needs_engine]


def cut_off(mesh: QuadMesh, height: float) -> QuadMesh:
    # Without the quads above.
    return QuadMesh(mesh.points, mesh.quads[mesh.points[mesh.quads][:, :, 2].max(axis=1) <= height])


def test_kept_lets_a_step_be_that_only_moves_a_little():
    mesh = capsule()
    after = moved(mesh, (0.1, 0, 0))

    assert KeptSurface(mesh.points).kept(mesh, after) is after


def test_kept_refuses_a_step_that_cuts_a_part_away():
    mesh = capsule()

    assert KeptSurface(mesh.points).kept(mesh, cut_off(mesh, ROWS / 2)) is None


def test_kept_hands_back_only_the_piece_that_was_spoiled():
    sound, spoiled = cube(), moved(capsule(), (30, 0, 0))
    before = together(sound, spoiled)
    after = together(moved(sound, (0.1, 0, 0)), cut_off(spoiled, ROWS / 2))

    kept = KeptSurface(before.points).kept(before, after)

    assert len(kept.quads) == len(before.quads)
    assert kept.points[: len(sound.points), 0].min() == pytest.approx(0.1)


def test_kept_moves_a_piece_only_as_far_as_it_is_not_crushed():
    whole, crushed = cube(), moved(cube(), (20, 0, 0))
    before = together(whole, crushed)
    points = before.points.copy()
    points[len(whole.points) :, 2] = 4

    kept = KeptSurface(before.points).kept(before, QuadMesh(points, before.quads))

    height = numpy.ptp(kept.points[len(whole.points) :, 2])
    assert 6 < height < 8
