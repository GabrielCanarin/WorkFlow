import numpy
import pytest
from bent_sheets import bent_sheet, crossed_walls, fold_line
from quad_sheets import quad_sheet
from surface_shapes import cube
from thin_tube import rim_at, thin_tube

from wf_create.services.corner_steps import corners, finish, reinforce
from wf_create.services.polylines import Line
from wf_create.services.step_files import lines_of, loaded, saved_lines
from wf_create.services.surface_topology import halves

pytestmark = pytest.mark.blender

SIZE = 40


@pytest.fixture
def folded(tmp_path):
    # A sheet with one long corner, and quads whose rows run along it.
    points, quads, _ = bent_sheet(SIZE, 20.0)
    shape = {"points": points, "detailed": points, "triangles": halves(quads)}
    numpy.savez(tmp_path / "surface.npz", **shape, planes=numpy.zeros((0, 3)))
    numpy.savez(tmp_path / "clean.npz", **shape)
    corner = saved_lines("corner", [fold_line(SIZE, 20.0)])
    numpy.savez(tmp_path / "corners.npz", **shape, **corner)
    numpy.savez(tmp_path / "plain.npz", points=points, quads=quads)
    return tmp_path


def test_corners_keep_the_relief_beside_them_and_nowhere_else(tmp_path):
    box = cube(120)
    middle = (numpy.abs(box.points[:, :2]) < 0.05).all(axis=1) & (box.points[:, 2] == 1)
    detailed = box.points + middle[:, None] * (0, 0, 0.01)
    numpy.savez(
        tmp_path / "clean.npz", points=box.points, detailed=detailed, triangles=box.triangles
    )

    corners(0, str(tmp_path / "clean.npz"), str(tmp_path / "corners.npz"))

    found = loaded(str(tmp_path / "corners.npz"))
    edge = (numpy.abs(box.points) == 1).sum(axis=1) >= 2
    assert sum(line.length for line in lines_of(found, "corner")) == pytest.approx(24, rel=0.25)
    assert found["points"][edge] == pytest.approx(detailed[edge])
    assert found["points"][middle, 2].mean() < 1.007


def test_reinforce_writes_thinner_rows_beside_the_corner(folded):
    files = ("surface.npz", "clean.npz", "corners.npz", "plain.npz", "firm.npz")

    reinforce(2_000, *(str(folded / name) for name in files))

    made = loaded(str(folded / "firm.npz"))
    beside = numpy.abs(made["points"][:, 0] - 20) < 0.5
    assert SIZE**2 < len(made["quads"]) <= 2_000
    assert beside.sum() > SIZE + 1


def saved_for_finish(folder, quads, shape, lines, planes=()) -> None:
    triangles = halves(shape[1])
    numpy.savez(folder / "surface.npz", planes=numpy.reshape(planes, (-1, 3)))
    whole = {"points": shape[0], "detailed": shape[0], "triangles": triangles}
    numpy.savez(folder / "clean.npz", **whole)
    numpy.savez(folder / "corners.npz", **whole, **saved_lines("corner", lines))
    numpy.savez(folder / "best.npz", points=quads[0], quads=quads[1])


def finished(folder) -> numpy.ndarray:
    files = ("surface.npz", "clean.npz", "corners.npz", "best.npz", "finished.npz")
    finish(0, *(str(folder / name) for name in files))
    return loaded(str(folder / "finished.npz"))["points"]


def test_finish_keeps_the_mirror_and_moves_what_shows_through(tmp_path):
    points, quads, _ = crossed_walls()
    mesh = points, quads
    saved_for_finish(tmp_path, mesh, mesh, [], planes=(0.0, 0.0, 1.0))

    made = finished(tmp_path)

    reflected = made * (-1, 1, 1)
    gaps = numpy.linalg.norm(made[:, None] - reflected[None], axis=2).min(axis=1)
    assert len(made) == len(points)
    assert numpy.hypot(*made[:, [0, 2]].T).max() > 10.01
    assert gaps.max() < 1e-6


def test_finish_puts_a_row_on_the_rim(tmp_path):
    points, quads = thin_tube(40, 14)
    top = numpy.arange(40) + 14 * 40
    points[top, 2] -= 0.05 * (1 + numpy.sin(1.7 * numpy.arange(40)))
    shape = thin_tube(300, 120)
    saved_for_finish(tmp_path, (points, quads), shape, [rim_at(2.0)])

    made = finished(tmp_path)

    assert made[top, 2] == pytest.approx(2, abs=0.015)


def test_finish_puts_loops_in_a_small_ring_of_the_shape(tmp_path):
    points, quads = quad_sheet(2 * SIZE, 2 * SIZE)
    turn = numpy.linspace(0, 2 * numpy.pi, 60)
    middle, radius = SIZE, 3.0
    x, y = middle + radius * numpy.cos(turn), middle + radius * numpy.sin(turn)
    ring = Line(numpy.stack((x, y, 0 * turn), axis=1), closed=True)
    saved_for_finish(tmp_path, (points, quads), (points, quads), [ring])

    made = finished(tmp_path)

    away = numpy.linalg.norm(made[:, :2] - middle, axis=1)
    assert (numpy.abs(away - radius) < 0.1).sum() >= 12
