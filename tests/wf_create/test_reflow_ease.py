import numpy
import pytest
from quad_doubles import needs_engine
from reflow_tubes import COLUMNS, ROWS, open_tube, shape_of

from wf_create.reflow.limbs import ease
from wf_create.reflow.limbs.ease import eased
from wf_create.reflow.native import folded_points
from wf_create.reflow.quad_mesh import QuadMesh

pytestmark = [pytest.mark.blender, needs_engine]

MIDDLE = ROWS // 2


def with_a_new_row(tube: QuadMesh) -> QuadMesh:
    # The row halfway up lies a little higher than before.
    points = tube.points.copy()
    points[points[:, 2] == MIDDLE, 2] += 0.2
    return QuadMesh(points, tube.quads)


def one_pushed(mesh: QuadMesh) -> QuadMesh:
    # One vertex of the new row goes past the next two rows.
    points = mesh.points.copy()
    points[MIDDLE * COLUMNS, 2] += 3
    return QuadMesh(points, mesh.quads)


def finish_moves_all_by(monkeypatch, way) -> list[tuple[int, float | None]]:
    told = []

    def finished(_shape, mesh, part_of):
        told.append((len(mesh.quads), part_of))
        return QuadMesh(mesh.points + way, mesh.quads)

    monkeypatch.setattr(ease, "finished", finished)
    return told


def test_eased_without_new_vertices_gives_the_mesh_back():
    tube = open_tube()

    assert eased(shape_of(tube), tube, tube) is tube


def test_eased_takes_the_finish_whole_on_the_new_row_and_less_on_each_next_one(monkeypatch):
    tube = open_tube()
    after = with_a_new_row(tube)
    finish_moves_all_by(monkeypatch, (0, 0, 0.1))

    done = eased(shape_of(tube), tube, after)

    rises = (done.points - after.points)[:, 2].reshape(-1, COLUMNS)
    fading = [0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.08, 0.06, 0.04, 0.02, 0]
    assert rises[MIDDLE - 5 : MIDDLE + 6, 0] == pytest.approx(fading)
    assert numpy.ptp(rises, axis=1) == pytest.approx(0)
    assert rises[: MIDDLE - 5] == pytest.approx(0)


def test_eased_takes_back_what_folds(monkeypatch):
    tube = open_tube()
    after = with_a_new_row(tube)
    monkeypatch.setattr(ease, "finished", lambda _shape, mesh, **_: one_pushed(mesh))

    done = eased(shape_of(tube), tube, after)

    assert folded_points(one_pushed(after)).any()
    assert not folded_points(done).any()


def test_eased_hands_a_large_mesh_to_the_finish_in_part(monkeypatch):
    tube = open_tube(rows=500)
    told = finish_moves_all_by(monkeypatch, (0, 0, 0.1))

    done = eased(shape_of(tube), tube, with_a_new_row(tube))

    ((quads, edge),) = told
    assert quads < 40 * COLUMNS
    assert edge == pytest.approx(1, abs=0.01)
    beyond = tube.points[:, 2] > 40
    assert done.points[beyond].tolist() == tube.points[beyond].tolist()


def test_eased_hands_a_small_mesh_to_the_finish_whole(monkeypatch):
    tube = open_tube()
    told = finish_moves_all_by(monkeypatch, (0, 0, 0.1))

    eased(shape_of(tube), tube, with_a_new_row(tube))

    assert told == [(len(tube.quads), None)]
