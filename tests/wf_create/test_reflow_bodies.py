import numpy
import pytest
from quad_doubles import needs_engine
from reflow_posts import COLUMNS, TOP, is_sound, level_line, part_of, post, slab

from wf_create.reflow.tubes.bodies import laid_bodies
from wf_create.reflow.tubes.even_rings import even_rings
from wf_create.reflow.tubes.sheet import Sheet

pytestmark = [pytest.mark.blender, needs_engine]

HIGH = 0.97


def unevenness(mesh) -> list[float]:
    # Of every closed row round the post where rows lean: how much higher its highest place is than
    # its lowest.
    rows = [mesh.points[ring] for ring in even_rings(Sheet(mesh))]
    return [float(numpy.ptp(row[:, 2])) for row in rows if 3.9 < row[:, 2].mean() < TOP - 0.3]


@pytest.fixture(scope="module")
def shape():
    return post(4)


@pytest.fixture(scope="module")
def pegged():
    # The mesh with what became of it.
    mesh = post(peg=True, lean=0.4)
    part = part_of(post(4, peg=True), level_line(TOP))
    return mesh, laid_bodies(part, mesh, HIGH)


def test_laid_bodies_makes_leaning_rows_level(shape):
    mesh = post(lean=0.4)

    after = laid_bodies(part_of(shape, level_line(TOP)), mesh, HIGH)

    assert max(unevenness(mesh)) > 0.5
    assert max(unevenness(after)) < 0.02
    assert is_sound(after)


def test_laid_bodies_puts_a_row_on_a_line_of_the_shape(shape):
    part = part_of(shape, level_line(4.03), level_line(TOP))

    after = laid_bodies(part, post(lean=0.4), HIGH)

    on_line = numpy.abs(after.points[:, 2] - 4.03) < 0.01
    assert on_line.sum() == COLUMNS


def test_laid_bodies_keeps_what_stands_on_the_band(pegged):
    mesh, after = pegged

    end = numpy.linalg.norm(mesh.points[:, :2], axis=1) > 2.1
    peg = mesh.points[end & (mesh.points[:, 2] > 1.5)]
    kept = {tuple(point) for point in after.points.tolist()}
    assert is_sound(after)
    assert len(peg)
    assert all(tuple(point) in kept for point in peg.tolist())
    assert max(unevenness(after)) < 0.02


def test_laid_bodies_gives_back_a_tall_end_without_a_line():
    mesh = post(peg=True, lean=0.4)

    after = laid_bodies(part_of(post(4, peg=True)), mesh, HIGH)

    assert after is mesh


def test_laid_bodies_leaves_the_block_alone(pegged):
    mesh, after = pegged

    low = mesh.points[mesh.points[:, 2] < 0.9]
    kept = {tuple(point) for point in after.points.tolist()}
    assert all(tuple(point) in kept for point in low.tolist())


def test_laid_bodies_gives_back_a_mesh_nothing_turns_in():
    mesh = slab()

    assert laid_bodies(part_of(mesh), mesh, HIGH) is mesh
