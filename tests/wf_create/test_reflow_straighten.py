import numpy
import pytest
from quad_doubles import needs_engine
from reflow_blocks import block_of, cells
from reflow_tubes import (
    capsule,
    cube,
    dented,
    irregular,
    moved,
    open_tube,
    ring_at,
    shape_of,
    together,
    with_a_hole,
)

from wf_create.reflow.faults import faults
from wf_create.reflow.quad_mesh import QuadMesh
from wf_create.reflow.rows import straighten
from wf_create.reflow.rows.close import borders_of
from wf_create.reflow.rows.straighten import least_wrong, straightened

pytestmark = [pytest.mark.blender, needs_engine]

NO_RIM = numpy.zeros((0, 3))
DENTS = [(0, 12.5), (90, 9.5), (180, 14.5)]


def two_pieces() -> QuadMesh:
    return together(cube(), moved(capsule(), (30, 0, 0)))


def body_with_a_flap() -> QuadMesh:
    return block_of(cells((-6, 6), (-3, 4), (0, 6)) | cells((-6, 6), (0, 1), (-16, 0)))


@pytest.mark.parametrize("make", [cube, capsule, open_tube, two_pieces, body_with_a_flap])
def test_straightened_without_guides_leaves_nothing_wrong(make):
    mesh = make()
    shape = shape_of(mesh)

    after = straightened(shape, mesh)

    found = faults(after, borders_of(shape))
    assert (found.open, found.shared, found.folds, found.crossings) == (0, 0, 0, 0)


def test_straightened_takes_dents_out_and_closes_a_hole():
    shape = shape_of(capsule(), (ring_at(6), ring_at(18)))
    rough = with_a_hole(dented(capsule(), DENTS), 45, 16.5)

    after = straightened(shape, rough)

    assert len(irregular(rough)) > 17
    assert len(irregular(after)) == 8
    assert faults(after, NO_RIM).open == 0


def test_straightened_lets_an_error_of_a_step_go_up(monkeypatch):
    def failing(*_given):
        raise ValueError("no rows")

    monkeypatch.setattr(straighten, "rejoined", failing)

    with pytest.raises(ValueError, match="no rows"):
        straightened(shape_of(cube()), cube())


@pytest.mark.parametrize(("few", "looks"), [(250, 2), (4, 1)])
def test_straightened_looks_twice_only_where_few_vertices_are_irregular(monkeypatch, few, looks):
    # The eight corners of the domes stay irregular.
    calls = []

    def refilled(_shape, mesh):
        calls.append(mesh)
        return mesh

    monkeypatch.setattr(straighten, "refilled", refilled)
    monkeypatch.setattr(straighten, "_FEW_IRREGULAR", few)

    straightened(shape_of(capsule()), capsule())

    assert len(calls) == looks


def test_least_wrong_is_the_first_with_nothing_wrong():
    torn = with_a_hole(capsule(), 45, 16.5)
    first, second = capsule(), capsule()

    assert least_wrong([torn, first, second], NO_RIM) is first


def test_least_wrong_without_a_good_one_is_the_one_with_the_least():
    one_hole = with_a_hole(capsule(), 45, 16.5)
    two_holes = with_a_hole(one_hole, 200, 6.5)

    assert least_wrong([two_holes, one_hole], NO_RIM) is one_hole
