from concurrent.futures import ThreadPoolExecutor

import numpy
import pytest
from quad_doubles import needs_engine
from reflow_tubes import (
    COLUMNS,
    ROWS,
    capsule,
    cube,
    dented,
    irregular,
    open_tube,
    ring_at,
    shape_of,
)

from wf_create.reflow.quad_mesh import QuadMesh, edge_uses
from wf_create.reflow.rows.followed import followed
from wf_create.reflow.rows.lines import with_lines
from wf_create.reflow.rows.refill import refilled
from wf_create.reflow.rows.strips import rejoined
from wf_create.reflow.rows.weave import longest_row

pytestmark = [pytest.mark.blender, needs_engine]

DENTS = [(0, 12.5), (90, 9.5), (180, 14.5), (300, 5.5)]


def same(one: QuadMesh, other: QuadMesh) -> bool:
    return numpy.array_equal(one.quads, other.quads) and numpy.array_equal(one.points, other.points)


def borders(mesh: QuadMesh) -> int:
    return int((edge_uses(mesh.quads)[1] != 2).sum())


@pytest.mark.parametrize("make", [cube, capsule, open_tube])
@pytest.mark.parametrize("step", [refilled, rejoined, with_lines])
def test_steps_without_guides_leave_a_good_mesh_as_it_is(step, make):
    mesh = make()

    after = step(shape_of(mesh), mesh)

    assert len(after.quads) == len(mesh.quads)
    assert len(irregular(after)) == len(irregular(mesh))
    assert borders(after) == borders(mesh)


def test_refilled_takes_dents_out():
    mesh = dented(capsule(), DENTS)

    after = refilled(shape_of(capsule()), mesh)

    assert len(irregular(after)) < len(irregular(mesh))
    assert borders(after) == 0


def test_refilled_keeps_the_row_on_a_guide():
    mesh = dented(capsule(), DENTS)
    shape = shape_of(capsule(), (ring_at(7),))

    after = refilled(shape, mesh)

    assert len(followed(shape, after, 1.0).edges) >= len(followed(shape, mesh, 1.0).edges)


def test_refilled_two_at_a_time_are_as_one_after_the_other():
    given = [
        (shape_of(capsule(), (ring_at(7),)), dented(capsule(), DENTS)),
        (shape_of(capsule(2), quad=0.5), dented(capsule(2), DENTS[:2])),
    ] * 4
    alone = [refilled(*each) for each in given]

    with ThreadPoolExecutor(len(given)) as pool:
        together = list(pool.map(lambda each: refilled(*each), given))

    assert all(map(same, alone, together))


def test_rejoined_makes_the_longest_row_shorter():
    mesh = dented(capsule(2), [(0, 12.5), (90, 12.5), (180, 12.5)])

    after = rejoined(shape_of(capsule(), quad=0.5), mesh)

    assert longest_row(after.quads) < longest_row(mesh.quads) / 2
    assert borders(after) == 0


def test_with_lines_lays_a_row_on_a_guide_that_has_none():
    mesh = dented(capsule(), DENTS[:3])
    shape = shape_of(capsule(), (ring_at(12),))

    after = with_lines(shape, mesh)

    assert len(followed(shape, mesh, 1.0).edges) < COLUMNS
    assert len(followed(shape, after, 1.0).edges) == COLUMNS
    assert borders(after) == 0


def test_with_lines_leaves_out_guides_shorter_than_two_quads():
    mesh = capsule()
    short = ring_at(12, radius=0.1)

    assert with_lines(shape_of(mesh, (short,)), mesh) is mesh


def test_longest_row_of_a_tube_goes_up_it():
    tube = open_tube()

    assert longest_row(tube.quads) * len(tube.quads) == ROWS + 1
