import numpy
import pytest
from surface_shapes import flat

from wf_create.services.surface_gaps import filled, released_sides
from wf_create.services.surface_topology import Surface

pytestmark = pytest.mark.blender


def sides_along(surface: Surface, column: float) -> numpy.ndarray:
    # Both sides of every edge that runs along x = column.
    ends = surface.points[surface.triangles][:, :, 0]
    following = numpy.roll(ends, -1, axis=1)
    faces, corners = numpy.nonzero((ends == column) & (following == column))
    return numpy.stack((numpy.ones_like(faces), faces, corners), axis=1)


def without(surface: Surface, low: float, high: float) -> Surface:
    middle = surface.middles()[:, 0]
    return Surface.of(surface.points, surface.triangles[(middle < low) | (middle > high)])


def test_released_sides_lets_go_of_what_closes_in_a_gap():
    sheet = Surface.of(*flat(30, 30))
    sharp = numpy.concatenate([sides_along(sheet, column) for column in (5, 14, 16)])

    kept = released_sides(sheet, sharp, without(sheet, 14, 16))

    assert kept.tolist() == sides_along(sheet, 5).tolist()


def test_released_sides_lets_go_of_the_hollow_side_first():
    # A step: the corner that stands out is the one that shows.
    sheet = Surface.of(*flat(30, 30))
    outer, inner = sides_along(sheet, 14), sides_along(sheet, 16) * (0, 1, 1)
    traced = without(sheet, 14, 16)

    kept = released_sides(sheet, numpy.concatenate((outer, inner)), traced)

    assert kept.tolist() == outer.tolist()
    assert not len(released_sides(sheet, kept, traced))


def test_released_sides_holds_the_open_border():
    sheet = Surface.of(*flat(30, 30))
    border = sides_along(sheet, 0)

    kept = released_sides(sheet, border, without(sheet, 0, 3))

    assert kept.tolist() == border.tolist()


def test_released_sides_holds_the_lines_that_only_end_at_a_gap():
    # Tracing again without them would leave the same gap.
    sheet = Surface.of(*flat(30, 30))
    sharp = sides_along(sheet, 14)[:4]

    kept = released_sides(sheet, sharp, without(sheet, 14, 16))

    assert kept.tolist() == sharp.tolist()


def test_released_sides_lets_go_of_all_around_a_gap_they_only_partly_close():
    sheet = Surface.of(*flat(30, 30))
    beside = sides_along(sheet, 14)
    partly, near, far = beside[: len(beside) // 4], sides_along(sheet, 11), sides_along(sheet, 28)

    kept = released_sides(sheet, numpy.concatenate((partly, near, far)), without(sheet, 14, 16))

    assert kept.tolist() == far.tolist()


def squares(side: int) -> tuple[numpy.ndarray, numpy.ndarray]:
    x, y = numpy.meshgrid(numpy.arange(side + 1.0), numpy.arange(side + 1.0))
    points = numpy.stack((x, y, numpy.zeros_like(x)), axis=-1).reshape(-1, 3)
    start = (numpy.arange(side)[:, None] * (side + 1) + numpy.arange(side)).ravel()
    return points, numpy.stack((start, start + 1, start + side + 2, start + side + 1), axis=1)


def lost(quads: numpy.ndarray, points: numpy.ndarray, low: float, high: float) -> numpy.ndarray:
    middle = points[quads].mean(axis=1)[:, :2]
    return quads[~((middle > low) & (middle < high)).all(axis=1)]


@pytest.mark.parametrize("high", [6, 7, 9])
def test_filled_closes_a_gap_with_quads_that_face_the_same_way(high):
    points, quads = squares(20)
    sheet = Surface.of(*flat(20, 20))

    places, faces = filled(points, lost(quads, points, 5, high), sheet)

    first, second = places[faces[:, 2]] - places[faces[:, 0]], places[faces[:, 3]]
    normals = numpy.cross(first, second - places[faces[:, 1]])
    assert len(faces) == 400
    assert normals[:, 2] == pytest.approx(2)


def test_filled_closes_two_gaps_that_share_a_corner():
    points, quads = squares(20)
    open_twice = lost(lost(quads, points, 5, 7), points, 7, 9)

    _, faces = filled(points, open_twice, Surface.of(*flat(20, 20)))

    assert len(faces) == 400


def test_filled_leaves_the_holes_of_the_surface_open():
    points, quads = squares(20)
    corners, triangles = flat(20, 20)
    middle = corners[triangles].mean(axis=1)[:, :2]
    hole = ((middle > 5) & (middle < 9)).all(axis=1)
    holed = lost(quads, points, 5, 9)

    places, faces = filled(points, holed, Surface.of(corners, triangles[~hole]))

    assert len(places) == len(points)
    assert faces.tolist() == holed.tolist()
