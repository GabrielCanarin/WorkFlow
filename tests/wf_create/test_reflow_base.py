import numpy
import pytest
from quad_doubles import needs_engine
from quad_sheets import quad_sheet
from reflow_blocks import block_of, cells, two_sheets, with_one_through
from reflow_shapes import straight, surface_of
from surface_shapes import cube, flat

from wf_create.core.mirror import Plane
from wf_create.reflow.crossing import crossing_quads
from wf_create.reflow.faults import Faults, faults
from wf_create.reflow.quad_mesh import QuadMesh, edge_uses, edges_of, median_edge, unique_pairs
from wf_create.reflow.shape import Shape, Surface
from wf_create.services.step_files import saved_lines

NOTHING = Faults(0, 0, 0, 0, 0)


def sheet(across: int = 6, along: int = 4) -> QuadMesh:
    return QuadMesh(*quad_sheet(across, along))


def test_edges_of_quads_are_there_once_in_order():
    edges = edges_of(numpy.array([[3, 1, 0, 2], [1, 3, 5, 4]]))

    assert edges.tolist() == [[0, 1], [0, 2], [1, 3], [1, 4], [2, 3], [3, 5], [4, 5]]


def test_edge_uses_counts_the_faces_of_every_edge():
    edges, uses = edge_uses(numpy.array([[3, 1, 0, 2], [1, 3, 5, 4]]))

    assert edges[uses == 2].tolist() == [[1, 3]]
    assert uses.sum() == 8


@pytest.mark.parametrize(
    ("directed", "left"), [(False, [[1, 2], [3, 4]]), (True, [[1, 2], [2, 1], [4, 3]])]
)
def test_unique_pairs_keep_their_direction_when_asked(directed, left):
    pairs = [(2, 1), (4, 3), (1, 2), (2, 1)]

    assert unique_pairs(pairs, directed=directed).tolist() == left


def test_median_edge_of_a_sheet_is_the_side_of_its_quads():
    points, quads = quad_sheet(6, 4)

    assert median_edge(QuadMesh(points * 3, quads)) == pytest.approx(3 * median_edge(sheet()))


def test_crossing_quads_are_those_that_go_through_each_other():
    mesh = two_sheets(0.5)
    through = QuadMesh(with_one_through(mesh), mesh.quads)

    assert crossing_quads(mesh) == set()
    crossing = crossing_quads(through)
    assert crossing
    assert all(one < other for one, other in crossing)


def test_crossing_quads_since_a_number_leaves_out_the_older_pairs():
    mesh = two_sheets(0.5)
    through = QuadMesh(with_one_through(mesh), mesh.quads)
    whole = crossing_quads(through)
    since = sorted(other for _, other in whole)[len(whole) // 2]

    late = crossing_quads(through, since)

    assert late == {pair for pair in whole if pair[1] >= since}
    assert crossing_quads(through, len(mesh.quads)) == set()


def test_faults_of_a_block_are_none():
    found = faults(block_of(cells((0, 3), (0, 3), (0, 3))))

    assert found == NOTHING
    assert not found.any()


def test_faults_count_open_edges_only_away_from_the_borders_of_the_shape():
    mesh = sheet(12, 12)
    hole = QuadMesh(mesh.points, numpy.delete(mesh.quads, 12 * 6 + 6, axis=0))
    border = mesh.points[numpy.unique(edges_of(mesh.quads)[edge_uses(mesh.quads)[1] == 1])]

    assert faults(hole).open == 48 + 4
    assert faults(hole, border).open == 4
    assert faults(mesh, border) == NOTHING


def test_faults_of_a_wall_through_another_are_crossings():
    mesh = two_sheets(0.5)

    found = faults(QuadMesh(with_one_through(mesh), mesh.quads))

    assert found.crossings == len(crossing_quads(QuadMesh(with_one_through(mesh), mesh.quads)))
    assert found.no_worse_than(found)
    assert NOTHING.no_worse_than(found)
    assert not found.no_worse_than(NOTHING)


def two_blocks(apart: float) -> tuple[QuadMesh, numpy.ndarray]:
    # The second one marked as a tube of its own.
    one = block_of(cells((0, 3), (0, 3), (0, 3)))
    points = numpy.concatenate((one.points, one.points + apart))
    quads = numpy.concatenate((one.quads, one.quads + len(one.points)))
    return QuadMesh(points, quads), numpy.repeat((0, 1), len(one.quads))


def test_faults_let_a_tube_go_into_the_body():
    mesh, tubes = two_blocks(apart=0.4)

    assert faults(mesh).crossings
    assert faults(mesh, tubes=tubes) == NOTHING


def test_faults_of_a_tube_that_hangs_on_the_body_does_not_count_as_one():
    mesh, tubes = two_blocks(apart=0.4)
    tubes[0] = 1

    found = faults(mesh, tubes=tubes)

    assert found.false_marks
    assert found.crossings == faults(mesh).crossings


def shape_of(mesh: QuadMesh, *guides, mirror: float | None = None) -> Shape:
    triangles = numpy.concatenate((mesh.quads[:, :3], mesh.quads[:, [0, 2, 3]]))
    surface = surface_of(
        (mesh.points, triangles), mirror=None if mirror is None else Plane(0, mirror)
    )
    return Shape.of(surface, guides, mesh)


def test_shape_with_lines_on_one_side_of_its_mirror_gets_them_on_both():
    middle = 3.0

    shape = shape_of(sheet(), straight((4, 0, 0), (4, 4, 0)), mirror=middle)

    given, other = shape.guides
    assert given.points[:, 0] == pytest.approx(4)
    assert other.points[:, 0] == pytest.approx(2)


@pytest.mark.parametrize(
    "lines",
    [
        [((4, 0, 0), (4, 4, 0)), ((2, 0, 0), (2, 4, 0))],
        [((0, 1, 0), (6, 1, 0))],
        [],
    ],
    ids=["both sides", "across", "none"],
)
def test_shape_with_lines_on_both_sides_or_none_keeps_what_it_has(lines):
    shape = shape_of(sheet(), *(straight(*ends) for ends in lines), mirror=3.0)

    assert len(shape.guides) == len(lines)


def test_shape_as_laid_drops_a_mirror_the_quads_do_not_have():
    mesh = sheet(10, 10)
    shape = shape_of(mesh, mirror=5.0)
    moved = numpy.add(mesh.points, (0.25, 0, 0))

    assert shape.as_laid(mesh) is shape
    alone = shape.as_laid(QuadMesh(moved, mesh.quads))
    assert alone.mirror is None
    assert alone.unlike is None


@needs_engine
def test_shape_finds_the_nearest_places_on_it():
    box = cube(4)
    shape = Shape(box.points, box.triangles, 0.5, [])

    places, normals, _, away = shape.nearest(numpy.array([(0.1, 0.2, 3.0)]))

    assert places[0] == pytest.approx((0.1, 0.2, 1.0))
    assert normals[0] == pytest.approx((0, 0, 1))
    assert away[0] == pytest.approx(2)
    assert shape.size == pytest.approx(2)


@pytest.mark.parametrize(("turn", "upright"), [(0.4, True), (2.5, False)])
def test_surface_read_knows_only_an_upright_mirror(tmp_path, turn, upright):
    points, triangles = flat(4, 4)
    own = numpy.arange(len(points)) < 3
    numpy.savez(tmp_path / "clean.npz", points=points, triangles=triangles, detailed=points + 1)
    numpy.savez(
        tmp_path / "corners.npz",
        points=points + 2,
        triangles=triangles,
        detailed=points + 1,
        **saved_lines("corner", [straight((0, 0, 0), (4, 0, 0))]),
    )
    numpy.savez(tmp_path / "twin.npz", alike=True, turn=turn, place=2.0, apart=own)

    surface = Surface.read(tmp_path)

    assert surface.points == pytest.approx(points + 1)
    assert surface.clean == pytest.approx(points)
    assert surface.calm == pytest.approx(points + 2)
    assert len(surface.corners) == 1
    assert surface.mirror == (Plane(0, 2.0) if upright else None)
    assert surface.unlike.sum() == (3 if upright else 0)
