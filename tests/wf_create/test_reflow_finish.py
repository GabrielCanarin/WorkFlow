import numpy
import pytest
from quad_doubles import needs_engine
from quad_sheets import quad_sheet
from reflow_tubes import COLUMNS, ROWS, capsule, open_tube, ring_at, shape_of

from wf_create.reflow.native import folded_points
from wf_create.reflow.quad_mesh import QuadMesh
from wf_create.reflow.rows.finish import eased, finished
from wf_create.reflow.rows.judged import judged
from wf_create.reflow.rows.twins import twins_of

pytestmark = [pytest.mark.blender, needs_engine]


def shaken(mesh: QuadMesh, by: float = 0.12) -> QuadMesh:
    chance = numpy.random.default_rng(0)
    return QuadMesh(mesh.points + chance.normal(0, by, mesh.points.shape), mesh.quads)


def test_judged_square_quads_have_no_flaw():
    marks = judged(QuadMesh(*quad_sheet(5, 5)))

    assert marks.slant.max() == pytest.approx(0, abs=1e-6)
    assert marks.bend.max() == pytest.approx(0, abs=1e-5)
    assert marks.jump.max() == marks.taper.max() == pytest.approx(1)


def test_judged_leaning_quads_are_slanted_only():
    points, quads = quad_sheet(5, 5)
    points[:, 0] += points[:, 1]

    marks = judged(QuadMesh(points, quads))

    assert marks.slant == pytest.approx(45)
    assert marks.jump.max() == pytest.approx(1)


def test_judged_one_wide_row_jumps():
    points, quads = quad_sheet(5, 5)
    points[points[:, 0] > 2, 0] += 1

    marks = judged(QuadMesh(points, quads))

    assert marks.jump.reshape(5, 5)[:, 0] == pytest.approx([1, 2, 2, 2, 1])


@pytest.mark.parametrize("step", [eased, finished])
@pytest.mark.parametrize("make", [capsule, open_tube])
def test_finish_evens_a_shaken_mesh_and_keeps_its_quads(step, make):
    mesh = make()
    rough = shaken(mesh)

    after = step(shape_of(mesh), rough)

    assert after.quads.tolist() == mesh.quads.tolist()
    assert judged(after).slant.mean() < judged(rough).slant.mean() / 2
    assert not folded_points(after).any()


def test_finished_takes_a_row_onto_its_guide():
    mesh = capsule()
    shape = shape_of(mesh, (ring_at(6.3),))

    after = finished(shape, mesh)

    row = mesh.points[:, 2] == 6
    assert after.points[row, 2] == pytest.approx(numpy.full(COLUMNS, 6.3), abs=0.05)


def test_finished_makes_the_rows_beside_a_guide_thinner():
    mesh = capsule()

    after = finished(shape_of(mesh, (ring_at(12),)), mesh)

    fourth, fifth, twelfth, thirteenth = (
        after.points[mesh.points[:, 2] == row, 2].mean() for row in (4, 5, 12, 13)
    )
    assert thirteenth - twelfth < 0.8 * (fifth - fourth)


def test_finished_keeps_both_sides_alike():
    mesh = capsule()
    shape = shape_of(mesh, (ring_at(6),), mirror=0.0)
    twins = twins_of(mesh, shape, 1.0).vertices

    after = finished(shape, shaken(mesh, 0.05))

    assert (twins >= 0).all()
    away = numpy.linalg.norm(shape.mirrored(after.points) - after.points[twins], axis=1)
    assert away.mean() < 0.01


def test_finished_part_of_a_mesh_holds_its_border():
    tube = open_tube()

    after = finished(shape_of(capsule()), tube, part_of=1.0)

    border = numpy.isin(tube.points[:, 2], (0, ROWS))
    assert after.points[border] == pytest.approx(tube.points[border], abs=0.05)
