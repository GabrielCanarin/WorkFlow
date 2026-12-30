import numpy
import pytest
from quad_doubles import needs_engine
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
)

from wf_create.reflow.polish import polish
from wf_create.reflow.polish.marks import Judge
from wf_create.reflow.polish.polish import polished
from wf_create.reflow.polish.search import with_fewer_irregular
from wf_create.reflow.quad_mesh import QuadMesh, edge_uses

pytestmark = [pytest.mark.blender, needs_engine]

FINER = 2
DENTS = [(0, 12.5), (90, 9.5), (180, 14.5)]


def rough() -> QuadMesh:
    return dented(capsule(FINER), DENTS)


def shape(guides=(), mirror=None):
    return shape_of(capsule(), guides, mirror, quad=1 / FINER)


def is_sound(mesh: QuadMesh) -> bool:
    sides = numpy.stack((mesh.quads, numpy.roll(mesh.quads, -1, axis=1)), axis=2).reshape(-1, 2)
    each_once = len(numpy.unique(sides, axis=0)) == len(sides)
    return each_once and bool((edge_uses(mesh.quads)[1] == 2).all())


@pytest.mark.parametrize("mesh", [cube(), capsule(), open_tube()])
def test_with_fewer_irregular_gives_a_good_mesh_back(mesh):
    assert with_fewer_irregular(shape_of(mesh), mesh) is mesh


def test_with_fewer_irregular_takes_dents_out():
    mesh = rough()

    after = with_fewer_irregular(shape(), mesh)

    assert len(irregular(mesh)) == 17
    assert len(irregular(after)) == 8
    assert is_sound(after)


def test_with_fewer_irregular_lays_both_sides_when_both_have_the_fault():
    mesh = dented(capsule(FINER), [(45, 12.25), (135, 12.25)])
    mirrored = shape(mirror=0.0)

    after = with_fewer_irregular(mirrored, mesh)

    left = after.points[irregular(after), 0] < 0
    assert len(irregular(after)) < len(irregular(mesh))
    assert left.sum() * 2 == len(left)


def test_with_fewer_irregular_leaves_an_open_border_as_it_is():
    tube = dented(open_tube(columns=16, rows=24), DENTS)

    after = with_fewer_irregular(shape_of(open_tube()), tube)

    assert len(irregular(after)) < len(irregular(tube))
    ends = [mesh.points[numpy.isin(mesh.points[:, 2], (0, 24))] for mesh in (tube, after)]
    assert ends[0].tolist() == ends[1].tolist()


def test_with_fewer_irregular_leaves_out_what_three_quads_share():
    mesh = rough()
    wing = mesh.points[mesh.quads[0]] + [[0, 0, 0], [0, 0, 0], [3, 3, 0], [3, 3, 0]]
    quads = numpy.concatenate(
        (mesh.quads, [[*mesh.quads[0, :2], len(mesh.points), len(mesh.points) + 1]])
    )
    torn = QuadMesh(numpy.concatenate((mesh.points, wing[2:])), quads)

    after = with_fewer_irregular(shape(), torn)

    uses = [edge_uses(each.quads)[1] for each in (torn, after)]
    assert (uses[0] != 2).sum() == (uses[1] != 2).sum() == 4


def test_polished_raises_the_mark():
    mesh = rough()

    after = polished(shape(), mesh)

    judge = Judge(shape())
    assert judge.mark(after) > judge.mark(mesh)


def test_polished_without_anything_to_win_gives_the_mesh_back():
    mesh = capsule()

    assert polished(shape_of(mesh), mesh) is mesh


def test_polished_gives_the_mesh_back_when_the_mark_falls(monkeypatch):
    mesh = rough()
    monkeypatch.setattr(Judge, "mark", lambda _self, given: 60.0 if given is mesh else 59.9)

    assert polished(shape(), mesh) is mesh


def test_polished_lets_an_error_of_a_step_go_up(monkeypatch):
    def failing(*_given):
        raise ValueError("the finish did not go through")

    monkeypatch.setattr(polish, "eased", failing)

    with pytest.raises(ValueError, match="did not go through"):
        polished(shape(), rough())


def test_mark_with_only_very_short_guides_is_the_one_without_guides():
    mesh = capsule()
    short = ring_at(12, radius=0.1)

    marks = [Judge(shape_of(mesh, guides)).mark(mesh) for guides in ((), (short,))]

    assert marks[0] == marks[1] > 0


def test_mark_falls_when_a_guide_has_no_row():
    mesh = capsule(FINER)

    on_row, beside = (Judge(shape((ring_at(height),))).mark(mesh) for height in (12, 12.25))

    assert beside < on_row


def test_mark_falls_with_dents():
    judge = Judge(shape())

    assert judge.mark(rough()) < judge.mark(capsule(FINER))


def test_faults_one_sided_only_with_a_mirror():
    mesh = together(moved(cube(), (4, 0, 0)), moved(cube(), (-12, 1, 0)))

    alone, mirrored = (
        Judge(shape_of(mesh, mirror=mirror)).faults(mesh)[0]["one-sided"] for mirror in (None, 0.0)
    )

    assert alone.max() == 0
    assert mirrored.max() > 0.5
