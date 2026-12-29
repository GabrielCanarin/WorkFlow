import numpy
import pytest
from quad_sheets import quad_sheet
from reflow_blocks import block_of, cells

from wf_create.reflow.quad_mesh import QuadMesh, edge_uses, edges_of
from wf_create.reflow.verdict import Verdict
from wf_create.services.surface_topology import halves

SIDE = 16


def sheet() -> QuadMesh:
    return QuadMesh(*quad_sheet(SIDE, SIDE))


def verdict_of(mesh: QuadMesh, count: int | None = None) -> Verdict:
    # On the shape that the quads themselves are.
    borders = edges_of(mesh.quads)[edge_uses(mesh.quads)[1] == 1]
    rims = mesh.points[numpy.unique(borders)]
    return Verdict(mesh.points, halves(mesh.quads), count or len(mesh.quads), rims)


def test_verdict_of_square_quads_on_their_own_shape_finds_nothing_wrong():
    mesh = sheet()

    verdict = verdict_of(mesh)

    assert verdict.wrong(mesh) == 0
    assert verdict.torn(mesh) == 0


def test_verdict_counts_what_is_lost_in_per_cent_of_the_shape():
    mesh = sheet()
    half = QuadMesh(mesh.points, mesh.quads[: SIDE * SIDE // 2])

    lost = verdict_of(mesh).torn(half)

    # A strip half a quad wide beside the rest is not lost yet.
    assert 100 * 7 / SIDE < lost < 100 * 9 / SIDE


def test_verdict_counts_quads_where_the_shape_has_nothing():
    mesh = sheet()
    above = QuadMesh(numpy.add(mesh.points, (0, 0, 2)), mesh.quads)
    both = QuadMesh(
        numpy.concatenate((mesh.points, above.points)),
        numpy.concatenate((mesh.quads, above.quads + len(mesh.points))),
    )
    verdict = verdict_of(mesh, count=2 * len(mesh.quads))

    assert verdict.wrong(both) - verdict.wrong(both, strays=False) == pytest.approx(50)


def test_verdict_counts_a_hole_twice_as_much_as_a_fold():
    mesh = sheet()
    middle = SIDE * SIDE // 2 + SIDE // 2
    hole = QuadMesh(mesh.points, numpy.delete(mesh.quads, middle, axis=0))

    torn = verdict_of(mesh).torn(hole)

    assert torn == pytest.approx(100 * 2 * 4 / (SIDE * SIDE - 1), abs=0.5)


def test_verdict_counts_slanted_squeezed_and_irregular_quads():
    mesh = block_of(cells((0, 4), (0, 4), (0, 4)))
    slanted = QuadMesh(mesh.points @ [[1, 0, 0], [2, 1, 0], [0, 0, 1]], mesh.quads)
    squeezed = QuadMesh(mesh.points * [1, 1, 5], mesh.quads)
    corners = 100 * 8 / len(mesh.points)

    assert verdict_of(mesh).wrong(mesh) == pytest.approx(0.5 * corners)
    # Four of the six sides of the block are drawn out, two of them stay as they are.
    assert verdict_of(squeezed).wrong(squeezed) == pytest.approx(0.5 * (corners + 100 * 4 / 6))
    assert verdict_of(slanted).wrong(slanted) == pytest.approx(0.5 * (corners + 100 * 2 / 6))


@pytest.mark.parametrize(("share", "wrong"), [(1.04, 0), (1.25, 10)])
def test_verdict_lets_the_count_be_a_little_off(share, wrong):
    mesh = sheet()

    verdict = verdict_of(mesh, count=round(len(mesh.quads) / share))

    assert verdict.wrong(mesh) == pytest.approx(wrong, abs=0.3)


def test_verdict_forgives_pieces_that_go_into_each_other():
    one = block_of(cells((0, 4), (0, 4), (0, 4)))
    both = QuadMesh(
        numpy.concatenate((one.points, one.points + 1.4)),
        numpy.concatenate((one.quads, one.quads + len(one.points))),
    )

    assert verdict_of(both).torn(both) == 0
