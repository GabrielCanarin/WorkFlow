import numpy
import pytest
from quad_sheets import quad_sheet

from wf_create.reflow.cuts.borders import Part
from wf_create.reflow.cuts.relaxed import relaxed
from wf_create.reflow.quad_mesh import QuadMesh
from wf_create.services.surface_fit import folded_vertices
from wf_create.services.surface_topology import Walls, halves, triangle_tree

pytestmark = pytest.mark.blender

ACROSS, ALONG = 12, 14


def sheet(heights: numpy.ndarray | None = None) -> QuadMesh:
    # heights: of the rows, from the cut at the bottom.
    points, quads = quad_sheet(ACROSS, ALONG)
    if heights is not None:
        points[:, 1] = numpy.concatenate(([0], numpy.cumsum(heights)))[points[:, 1].astype(int)]
    return QuadMesh(points, quads)


def walls(mesh: QuadMesh) -> Walls:
    return triangle_tree(mesh.points, halves(mesh.quads))


def rim_of(mesh: QuadMesh) -> numpy.ndarray:
    return numpy.flatnonzero(mesh.points[:, 1] == 0)


def slid(mesh: QuadMesh, rim: numpy.ndarray, far: float) -> numpy.ndarray:
    # Along the cut, most of all in the middle.
    places = mesh.points[rim].copy()
    places[:, 0] += far * numpy.sin(numpy.pi * places[:, 0] / ACROSS)
    return places


def test_relaxed_vertices_of_the_cut_are_where_they_have_to_be():
    mesh = sheet()
    rim = rim_of(mesh)
    places = slid(mesh, rim, 1.0)

    made = relaxed(Part(mesh, 1.0), rim, places, walls(mesh))

    assert made.points[rim] == pytest.approx(places)
    assert not folded_vertices(made.points, made.quads).any()


def test_relaxed_leaves_what_is_far_from_the_cut():
    mesh = sheet()
    rim = rim_of(mesh)

    made = relaxed(Part(mesh, 1.0), rim, slid(mesh, rim, 1.0), walls(mesh))

    far = mesh.points[:, 1] > 9
    assert made.points[far] == pytest.approx(mesh.points[far])
    assert made.points[~far] != pytest.approx(mesh.points[~far])


def first_rows(height: float, far: float) -> numpy.ndarray:
    # How high the six rows at the cut are, which were so high before its vertices went so far.
    mesh = sheet(numpy.where(numpy.arange(ALONG) < 6, height, 1.0))
    rim = rim_of(mesh)
    made = relaxed(Part(mesh, 1.0), rim, slid(mesh, rim, far), walls(mesh))
    assert not folded_vertices(made.points, made.quads).any()
    middle = made.points[mesh.points[:, 0] == ACROSS // 2]
    return numpy.diff(numpy.sort(middle[:, 1]))[:6]


def test_relaxed_keeps_rows_that_lie_close():
    heights = first_rows(0.25, 0.5)

    assert heights.min() > 0.2
    assert heights.max() < 0.45


def test_relaxed_rows_stay_even_when_the_cut_slides_far():
    heights = first_rows(0.5, 3.0)

    assert heights.max() < 1.3 * heights.min()


def test_relaxed_opens_what_was_folded():
    mesh = sheet()
    inside = int(numpy.flatnonzero((mesh.points == (6, 2, 0)).all(axis=1))[0])
    points = mesh.points.copy()
    points[inside] = 6.0, 4.2, 0
    folded = QuadMesh(points, mesh.quads)
    assert folded_vertices(folded.points, folded.quads).any()
    rim = rim_of(mesh)

    made = relaxed(Part(folded, 1.0), rim, mesh.points[rim], walls(mesh))

    assert not folded_vertices(made.points, made.quads).any()


def test_relaxed_keeps_a_fold_that_would_only_get_worse(monkeypatch):
    # As on a thin thing, where the middle of the neighbours is inside of it.
    mesh = sheet()
    rim = rim_of(mesh)
    one = int(numpy.flatnonzero((mesh.points == (6, 4, 0)).all(axis=1))[0])

    def with_a_fold(shared: QuadMesh, *_: object, **__: object) -> numpy.ndarray:
        points = shared.points.copy()
        points[one] += 0, 2.2, 0
        return points

    monkeypatch.setattr("wf_create.reflow.cuts.relaxed.squared", with_a_fold)
    monkeypatch.setattr(
        "wf_create.reflow.cuts.relaxed.neighbour_mean", lambda points, _: points[::-1]
    )

    made = relaxed(Part(mesh, 1.0), rim, mesh.points[rim], walls(mesh))

    others = numpy.arange(len(mesh.points)) != one
    assert made.points[others] == pytest.approx(mesh.points[others])


def test_relaxed_leaves_another_thing_right_beside_the_cut():
    mesh = sheet()
    rim, count = rim_of(mesh), len(mesh.points)
    crooked = numpy.add(mesh.points, (0, 0, -0.5))
    inside = (mesh.points[:, 0] % ACROSS > 0) & (mesh.points[:, 1] % ALONG > 0)
    crooked[inside] += 0.2 * numpy.sin(numpy.arange(inside.sum() * 3).reshape(-1, 3)) * (1, 1, 0)
    both = QuadMesh(
        numpy.concatenate((mesh.points, crooked)),
        numpy.concatenate((mesh.quads, mesh.quads + count)),
    )

    made = relaxed(Part(both, 1.0), rim, slid(mesh, rim, 1.0), walls(both))

    assert made.points[count:] == pytest.approx(crooked)
