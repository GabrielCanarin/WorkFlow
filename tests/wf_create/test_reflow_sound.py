import numpy
import pytest
from surface_shapes import cube, flat

from wf_create.reflow.sound import sound
from wf_create.services.surface_topology import counted_edges, cross


def volume(points: numpy.ndarray, triangles: numpy.ndarray) -> float:
    a, b, c = (points[corner] for corner in triangles.T)
    return float((a * cross(b, c)).sum() / 6)


def ways(triangles: numpy.ndarray) -> list[tuple[int, int]]:
    return list(zip(triangles.ravel(), numpy.roll(triangles, -1, axis=1).ravel(), strict=True))


def test_sound_leaves_a_mesh_with_nothing_wrong_as_it_is():
    box = cube(3)

    points, triangles = sound(box.points, box.triangles)

    assert points is box.points
    assert triangles is box.triangles


def test_sound_turns_the_few_triangles_that_face_the_other_way():
    box = cube(3)
    wrong = box.triangles.copy()
    wrong[[2, 5, 17]] = wrong[[2, 5, 17]][:, ::-1]

    points, triangles = sound(box.points, wrong)

    assert len(triangles) == len(box.triangles)
    assert volume(points, triangles) == pytest.approx(8)


def test_sound_keeps_every_triangle_once():
    box = cube(3)
    twice = numpy.concatenate((box.triangles, box.triangles[:4], box.triangles[4:6][:, ::-1]))

    points, triangles = sound(box.points, twice)

    assert len(triangles) == len(box.triangles)
    assert volume(points, triangles) == pytest.approx(8)


def test_sound_takes_out_flat_triangles_and_places_that_are_no_numbers():
    points, triangles = flat(4, 4)
    points[0, 2] = numpy.nan
    with_flat = numpy.concatenate((triangles, [(7, 7, 8)]))

    kept, left = sound(points, with_flat)

    assert numpy.isfinite(kept).all()
    assert len(kept) == len(points) - 1
    assert len(left) == (triangles != 0).all(axis=1).sum()
    assert sorted(numpy.unique(left)) == list(range(len(kept)))


def test_sound_joins_triangles_that_have_points_of_their_own():
    box = cube(3)
    apart = box.points[box.triangles].reshape(-1, 3)

    points, triangles = sound(apart, numpy.arange(len(apart)).reshape(-1, 3))

    assert len(points) == len(box.points)
    assert (counted_edges(triangles)[1] == 2).all()
    assert volume(points, triangles) == pytest.approx(8)


def test_sound_keeps_closed_walls_that_only_touch_apart():
    box = cube(3)
    points = numpy.concatenate((box.points, box.points + numpy.array([2, 2, 0])))
    triangles = numpy.concatenate((box.triangles, box.triangles + len(box.points)))

    assert len(sound(points, triangles)[0]) == len(points)


def test_sound_keeps_a_sheet_once_that_is_there_twice_with_points_of_its_own():
    points, triangles = flat(4, 4)
    twice = numpy.concatenate((points, points))

    kept = sound(twice, numpy.concatenate((triangles, triangles[:, ::-1] + len(points))))

    assert len(kept[0]) == len(points)
    assert kept[1].tolist() == triangles.tolist()


def test_sound_takes_out_points_without_a_triangle():
    points, triangles = flat(4, 4)
    loose = numpy.concatenate(([(9.0, 9.0, 9.0)], points))

    kept, left = sound(loose, triangles + 1)

    assert (kept == points).all()
    assert (left == triangles).all()


def test_sound_cuts_a_strip_with_one_side_where_its_ways_meet():
    points, triangles = strip_with_one_side()

    cut, left = sound(points, triangles)

    assert len(left) == len(triangles)
    assert len(cut) == len(points) + 2
    assert len(set(ways(left))) == 3 * len(left)
    # Taken for one place again, the points of the cut would close it.
    assert len(numpy.unique(numpy.round(cut, 3), axis=0)) == len(cut)


def strip_with_one_side(length: int = 12) -> tuple[numpy.ndarray, numpy.ndarray]:
    turn = numpy.arange(length) * 2 * numpy.pi / length
    out = numpy.stack((numpy.cos(turn), numpy.sin(turn), numpy.zeros(length)), axis=1)
    across = numpy.cos(turn / 2)[:, None] * out + numpy.sin(turn / 2)[:, None] * [0, 0, 1]
    points = numpy.concatenate((3 * out - across, 3 * out + across))
    triangles = []
    for first in range(length):
        after = first + 1
        low, high = (first, after), (first + length, after + length)
        if after == length:
            # After a whole turn the low edge goes on as the high one.
            low, high = (first, length), (first + length, 0)
        triangles += [(low[0], low[1], high[1]), (low[0], high[1], high[0])]
    return points, numpy.array(triangles)


@pytest.mark.parametrize(
    "triangles",
    [numpy.zeros((0, 3), dtype=int), numpy.array([(0, 0, 1)]), numpy.array([(0, 1, 2)])],
)
def test_sound_of_a_mesh_without_a_surface_says_so(triangles):
    points = numpy.array([(0.0, 0, 0), (1, 0, 0), (2, 0, 0)])

    with pytest.raises(ValueError, match="no surface"):
        sound(points, triangles)
