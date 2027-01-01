from concurrent.futures import Future

import pytest
from reflow_blocks import block_of, cells

from wf_create.reflow import steps
from wf_create.reflow.notes import Notes
from wf_create.reflow.quad_mesh import QuadMesh
from wf_create.reflow.rings.forms import Forms
from wf_create.reflow.shape import Shape
from wf_create.reflow.steps import finished_body
from wf_create.services.surface_topology import halves

BLOCK = block_of(cells((0, 4), (0, 4), (0, 4)))


def grown(mesh: QuadMesh, by: float) -> QuadMesh:
    return QuadMesh(mesh.points * by, mesh.quads)


def torn(mesh: QuadMesh) -> QuadMesh:
    return QuadMesh(mesh.points, mesh.quads[1:])


@pytest.fixture
def step(monkeypatch):
    # Every step gives back what it gets, unless a test says otherwise.
    def put(name: str, does) -> None:
        monkeypatch.setattr(steps, name, does)

    put("straightened", lambda _shape, mesh: mesh)
    put("polished", lambda _shape, mesh: mesh)
    put("ringed_limbs", lambda _shape, mesh: mesh)
    put("ringed_forms", lambda _shape, mesh, _forms: mesh)
    put("circled", lambda _shape, mesh: mesh)
    return put


def finished(notes: Notes | None = None):
    forms: Future[Forms] = Future()
    forms.set_result(Forms(1.0, None, []))
    shape = Shape(BLOCK.points, halves(BLOCK.quads), 1.0, [])
    return finished_body(shape, BLOCK, forms, notes or Notes(lambda _: None))


def test_finished_body_is_the_mesh_after_the_last_step(step):
    step("polished", lambda _, mesh: grown(mesh, 2))
    step("ringed_limbs", lambda _, mesh: grown(mesh, 3))

    body = finished()

    assert body.mesh.points == pytest.approx(BLOCK.points * 6)
    assert body.wrong == 0


def test_finished_body_has_the_circles_of_the_user_last(step):
    step("ringed_forms", lambda _, mesh, _forms: QuadMesh(mesh.points + 1, mesh.quads))
    step("circled", lambda _, mesh: grown(mesh, 2))

    assert finished().mesh.points == pytest.approx((BLOCK.points + 1) * 2)


def test_finished_body_goes_back_to_the_last_step_with_nothing_wrong(step):
    step("polished", lambda _, mesh: grown(mesh, 2))
    step("ringed_limbs", lambda _, mesh: torn(mesh))
    step("ringed_forms", lambda _, mesh, _forms: torn(mesh))

    body = finished()

    assert body.mesh.points == pytest.approx(BLOCK.points * 2)
    assert len(body.mesh.quads) == len(BLOCK.quads)


def test_finished_body_goes_on_without_a_step_that_breaks(step):
    def broken(*_):
        raise RuntimeError("no limb")

    step("ringed_limbs", broken)
    step("ringed_forms", lambda _, mesh, _forms: grown(mesh, 2))
    notes = Notes(lambda _: None)

    body = finished(notes)

    assert body.mesh.points == pytest.approx(BLOCK.points * 2)
    assert "without limbs: RuntimeError: no limb" in notes.text


def test_finished_body_counts_what_is_wrong(step):
    step("straightened", lambda _, mesh: torn(mesh))

    assert finished().wrong == 4


def test_finished_body_of_rows_that_break_keeps_the_quads_of_the_engine(step):
    def broken(*_):
        raise ValueError("no rows")

    step("straightened", broken)
    step("polished", lambda _, mesh: grown(mesh, 2))
    notes = Notes(lambda _: None)

    body = finished(notes)

    assert body.mesh.points == pytest.approx(BLOCK.points * 2)
    assert "without laying the rows again: ValueError: no rows" in notes.text
