import numpy
import pytest
import surface_shapes as shapes

from wf_create.services.polylines import Line
from wf_create.services.surface_cut import Opened, cut_along
from wf_create.services.surface_gaps import border_loops
from wf_create.services.surface_topology import Surface, connected_labels

pytestmark = pytest.mark.blender


def around(height: float, radius: float = 1.0, lean: float = 0.0) -> Line:
    angle = numpy.linspace(0, 2 * numpy.pi, 80)
    across, along = radius * numpy.cos(angle), radius * numpy.sin(angle)
    points = numpy.stack((across, along, height + lean * across), axis=1)
    points[-1] = points[0]
    return Line(points, True)


def parts(opened: Opened) -> list[numpy.ndarray]:
    triangles = opened.triangles
    labels = connected_labels(
        len(opened.points), triangles[:, [0, 1]].ravel(), triangles[:, [1, 2]].ravel()
    )
    own = labels[triangles[:, 0]]
    return [triangles[own == part] for part in numpy.unique(own)]


def area(points: numpy.ndarray, triangles: numpy.ndarray) -> float:
    return float(Surface.of(points, triangles).areas.sum())


def test_a_ring_around_a_post_makes_two_parts():
    post = shapes.cylinder()

    opened = cut_along(post.points, post.triangles, [around(1.93, lean=0.3)])

    lower, upper = parts(opened)
    assert area(opened.points, opened.triangles) == pytest.approx(post.areas.sum())
    for part in (lower, upper):
        assert len(border_loops(part)) == 2
    seam = opened.points[opened.seams]
    assert seam[..., 2] == pytest.approx(1.93 + 0.3 * seam[..., 0], abs=0.01)


def test_both_sides_of_a_cut_have_the_same_places():
    post = shapes.cylinder()

    opened = cut_along(post.points, post.triangles, [around(1.93)])

    lower, upper = (set(numpy.unique(part).tolist()) for part in parts(opened))
    on_seam = set(numpy.unique(opened.seams).tolist())
    assert not lower & upper
    for part in (lower, upper):
        assert {int(opened.same[vertex]) for vertex in part} & on_seam == on_seam
    assert (opened.points[opened.same] == opened.points).all()


def test_an_outline_on_a_wall_comes_out_as_a_patch():
    block = shapes.cube()
    corners = numpy.array([[-0.33, -0.41], [0.52, -0.37], [0.47, 0.44], [-0.36, 0.39]])
    corners = numpy.concatenate((corners, corners[:1]))
    outline = Line(numpy.concatenate((corners, numpy.ones((5, 1))), axis=1), True)

    opened = cut_along(block.points, block.triangles, [outline])

    whole, patch = sorted(parts(opened), key=len, reverse=True)
    x, y = corners.T
    inside = abs((x[:-1] * y[1:] - x[1:] * y[:-1]).sum()) / 2
    assert area(opened.points, patch) == pytest.approx(inside, rel=0.01)
    assert len(border_loops(whole)) == len(border_loops(patch)) == 1


def test_a_cut_over_the_edges_of_a_block_follows_them():
    block = shapes.cube()
    ring = numpy.array([[1, 1, 0.13], [-1, 1, 0.13], [-1, -1, 0.13], [1, -1, 0.13], [1, 1, 0.13]])

    opened = cut_along(block.points, block.triangles, [Line(ring, True)])

    assert sorted(area(opened.points, part) for part in parts(opened)) == pytest.approx(
        [4 + 8 * 0.87, 4 + 8 * 1.13], rel=0.01
    )


def test_a_mesh_of_a_few_large_triangles_is_cut_as_well():
    block = shapes.cube(side=1)

    opened = cut_along(block.points, block.triangles, [around(1, radius=0.6)])

    assert min(area(opened.points, part) for part in parts(opened)) == pytest.approx(
        numpy.pi * 0.36, rel=0.02
    )


def test_cuts_that_cross_make_four_parts():
    points, triangles = shapes.flat(20, 20)
    lines = [
        Line(numpy.array([[0, 9.3, 0], [20, 10.8, 0]])),
        Line(numpy.array([[10.4, 0, 0], [9.7, 20, 0]])),
    ]

    opened = cut_along(points, triangles, lines)

    assert len(parts(opened)) == 4
    assert area(opened.points, opened.triangles) == pytest.approx(400)


def test_two_cuts_close_together_leave_a_strip():
    post = shapes.cylinder()

    opened = cut_along(post.points, post.triangles, [around(1.93), around(1.97)])

    strip = min(parts(opened), key=lambda part: area(opened.points, part))
    assert area(opened.points, strip) == pytest.approx(2 * numpy.pi * 0.04, rel=0.03)


def test_a_cut_through_a_ring_opens_it():
    torus = shapes.ring()
    middle = numpy.linalg.norm(torus.points[:, :2], axis=1)
    large, small = (middle.max() + middle.min()) / 2, (middle.max() - middle.min()) / 2
    cut = around(0, radius=small).points[:, [0, 2, 1]] + (large, 0.01, 0)

    opened = cut_along(torus.points, torus.triangles, [Line(cut, True)])

    (whole,) = parts(opened)
    assert len(border_loops(whole)) == 2


def test_a_cut_leaves_the_other_wall_of_a_thin_plate_alone():
    points, triangles = shapes.plate(thick=0.02)
    angle = numpy.linspace(0, 2 * numpy.pi, 60)
    ring = numpy.stack((5 + 2 * numpy.cos(angle), 5 + 2 * numpy.sin(angle), 0 * angle), axis=1)
    ring[-1] = ring[0]

    opened = cut_along(points, triangles, [Line(ring, True)])

    patch = min(parts(opened), key=lambda part: area(opened.points, part))
    assert area(opened.points, patch) == pytest.approx(numpy.pi * 4, rel=0.02)


def test_a_line_that_ends_in_the_middle_leaves_no_cut():
    points, triangles = shapes.flat(20, 20)

    opened = cut_along(points, triangles, [Line(numpy.array([[0, 9.3, 0], [0.5, 9.3, 0]]))])

    assert len(opened.seams) == 0
    assert len(opened.points) == len(opened.same)


def outline(wide: float, high: float, angles: int = 4) -> Line:
    # On the upper face of a block, the way round that has its inside on the left.
    angle = numpy.linspace(0, 2 * numpy.pi, angles + 1) + numpy.pi / 4
    points = numpy.stack((wide * numpy.cos(angle), high * numpy.sin(angle), 1 + 0 * angle), axis=1)
    points[-1] = points[0]
    return Line(points * (2**0.5, 2**0.5, 1), True)


def straight_on_top(at: float) -> Line:
    # All the way round a block.
    places = [(at, 1, 1), (at, 1, -1), (at, -1, -1), (at, -1, 1), (at, 1, 1)]
    return Line(numpy.array(places, dtype=float), True)


def test_a_cut_stops_at_an_outline_drawn_after_it():
    block = shapes.cube()

    opened = cut_along(
        block.points, block.triangles, [straight_on_top(0.1), outline(0.5, 0.5)], around=[1]
    )

    whole = min(parts(opened), key=lambda part: area(opened.points, part))
    assert len(parts(opened)) == 3
    assert area(opened.points, whole) == pytest.approx(1, rel=0.02)


def test_an_outline_around_the_larger_side_keeps_the_cuts_outside_it():
    block = shapes.cube()
    under, above = (
        Line(block.tree().nearest(around(height, radius=3).points)[0], True)
        for height in (-0.9, -0.5)
    )

    opened = cut_along(block.points, block.triangles, [under, above], around=[1])

    assert len(parts(opened)) == 3


def rings_of_a_torus() -> tuple[Surface, Line, Line]:
    # Both ways round are such that the smaller piece between them is on the left.
    torus = shapes.ring()
    middle = numpy.linalg.norm(torus.points[:, :2], axis=1)
    large, small = (middle.max() + middle.min()) / 2, (middle.max() - middle.min()) / 2
    rings = []
    for turn in (0.3, -0.3):
        points = around(0, radius=small).points[:, [0, 2, 1]] + (large, 0, 0)
        points = points if turn > 0 else points[::-1]
        turned = numpy.array([[1, -turn, 0], [turn, 1, 0], [0, 0, (1 + turn**2) ** 0.5]])
        rings.append(Line(points @ turned.T / (1 + turn**2) ** 0.5, True))
    return torus, *rings


@pytest.mark.parametrize("count", [1, 2])
def test_an_outline_over_a_ring_takes_both_sides_to_cut_something_out(count):
    torus, *rings = rings_of_a_torus()
    through = Line(rings[0].points @ numpy.diag((1, 0.1, 1)), True)

    opened = cut_along(
        torus.points, torus.triangles, [through, *rings[:count]], around=range(1, count + 1)
    )

    # One side of it cuts nothing out, so the cut before it stays.
    assert set(opened.lines.tolist()) == ({0, 1} if count == 1 else {1, 2})


def test_without_some_of_its_seams_a_surface_is_whole_there():
    post = shapes.cylinder()
    opened = cut_along(post.points, post.triangles, [around(1.3), around(2.6)])

    left = opened.without(opened.lines == 0)

    assert len(parts(left)) == 2
    assert set(left.lines.tolist()) == {1}
    assert (left.points[left.same] == left.points).all()
