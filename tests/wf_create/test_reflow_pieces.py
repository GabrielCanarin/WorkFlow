import numpy
import pytest
from surface_shapes import cube, flat

from wf_create.reflow.pieces import Pieces
from wf_create.reflow.quad_mesh import QuadMesh

# A quad of these shapes is about one unit long.
SIDE = 10


def sheets(*places: tuple[float, float, float], side: int = SIDE):
    # Square sheets, each with a corner at one of the places.
    points, triangles = flat(side, side)
    given = [points + place for place in places]
    numbers = [triangles + index * len(points) for index in range(len(places))]
    return numpy.concatenate(given), numpy.concatenate(numbers)


def pieces_of(mesh, middle: float | None = None) -> Pieces:
    points, triangles = mesh
    return Pieces(points, triangles, len(triangles) // 2, middle)


def quads_on(pieces: Pieces, lifted: float = 0.0) -> QuadMesh:
    # The laid out squares as quads, `lifted` off the second half of them.
    points, triangles = pieces.laid_out
    quads = numpy.concatenate((triangles[::2, :3], triangles[1::2, 2:]), axis=1)
    points = points.copy()
    points[len(points) // 2 :, 2] += lifted
    return QuadMesh(points, quads)


def test_pieces_of_one_closed_box_are_not_worked_apart():
    box = cube(8)

    assert not Pieces(box.points, box.triangles, 384, None).apart


def test_pieces_of_a_sheet_and_a_crumb_are_not_worked_apart():
    points, triangles = sheets((0, 0, 0))
    crumb = numpy.array([(20.0, 0, 0), (21, 0, 0), (20, 1, 0)])
    mesh = (
        numpy.concatenate((points, crumb)),
        numpy.concatenate((triangles, [[len(points), len(points) + 1, len(points) + 2]])),
    )

    assert not pieces_of(mesh).apart


def test_pieces_with_split_seams_hang_together():
    points, triangles = sheets((0, 0, 0), (SIDE, 0, 0))

    pieces = pieces_of((points, triangles))

    assert len(pieces.areas) == 1
    assert len(pieces.rims) == 6 * SIDE


def test_pieces_close_to_each_other_are_laid_out_apart():
    pieces = pieces_of(sheets((0, 0, 0), (0.5, 0, 0.1), (0, 2, 0.2)))

    points, triangles = pieces.laid_out

    assert pieces.apart
    boxes = [points[triangles[pieces.piece == each]].reshape(-1, 3) for each in range(3)]
    for one in range(3):
        for other in range(one):
            off = numpy.maximum(
                boxes[one].min(axis=0) - boxes[other].max(axis=0),
                boxes[other].min(axis=0) - boxes[one].max(axis=0),
            )
            assert off.max() >= 7.9


def test_pieces_put_back_lie_where_they_were():
    pieces = pieces_of(sheets((0, 0, 0), (0.5, 0, 0.1), (0, 2, 0.2)))
    laid = quads_on(pieces)

    back = pieces.put_back(laid)

    assert (back.mesh.quads == laid.quads).all()
    assert (numpy.bincount(back.piece) == SIDE**2).all()
    for each in range(3):
        used = numpy.unique(back.mesh.quads[back.piece == each])
        own = numpy.unique(pieces.triangles[pieces.piece == each])
        assert back.mesh.points[used] == pytest.approx(pieces.points[own])


def test_pieces_left_and_right_take_the_quads_that_are_closer_to_the_shape():
    pieces = pieces_of(sheets((2, 0, 0), (-2 - SIDE, 0, 0)))
    back = pieces.put_back(quads_on(pieces, lifted=0.3))

    both = pieces.both_alike(back)

    assert both.mesh.points[:, 2] == pytest.approx(0)
    assert len(both.mesh.quads) == 2 * SIDE**2
    assert sorted(numpy.bincount(both.piece)) == [SIDE**2, SIDE**2]
    x = numpy.sort(both.mesh.points[:, 0])
    assert x == pytest.approx(-x[::-1])


def test_pieces_of_groups_share_the_work_and_keep_left_and_right_together():
    pieces = pieces_of(
        sheets((2, 0, 0), (-2 - SIDE, 0, 0), (2, 30, 0), (-2 - SIDE, 30, 0), (-5, 60, 0))
    )

    groups = pieces.groups(2)

    assert sorted(numpy.concatenate([own for own, _ in groups])) == [0, 1, 2, 3, 4]
    assert sum(share for _, share in groups) == pytest.approx(1)
    together = [set(own.tolist()) for own, _ in groups]
    of_x = [
        pieces.points[pieces.triangles[pieces.piece == each]][:, :, 0].mean() for each in range(5)
    ]
    for own in together:
        assert sum(of_x[each] for each in own) == pytest.approx(0, abs=1e-9)


def test_pieces_of_fewer_pairs_than_groups_make_fewer_groups():
    assert len(pieces_of(sheets((0, 0, 0), (0, 0, 5))).groups(4)) == 2


def test_pieces_only_some_of_them_are_a_mesh_of_their_own():
    pieces = pieces_of(sheets((0, 0, 0), (0, 0, 5), (0, 0, 9)))

    points, triangles = pieces.only(numpy.array([1]))

    assert len(points) == (SIDE + 1) ** 2
    assert triangles.max() == len(points) - 1
    assert points[:, 2] == pytest.approx(5)


def test_pieces_of_a_part_match_around_the_middle_of_the_whole():
    mesh = sheets((2, 0, 0), (-2 - SIDE, 0, 0))

    assert len(pieces_of(mesh, middle=0.0).groups(2)) == 1
    assert len(pieces_of(mesh, middle=3.0).groups(2)) == 2


def test_pieces_go_with_one_other_piece_each():
    # Two sheets so near each other that either would match both on the other side.
    here = [(2, 0, 0), (2, 0, 0.2)]
    there = [(-2 - SIDE, 0, 0), (-2 - SIDE, 0, 0.2)]

    pair = pieces_of(sheets(*here, *there), middle=0.0).layout.pair

    assert numpy.unique(pair, return_counts=True)[1].tolist() == [2, 2]


def test_pieces_move_what_lies_on_them_to_where_they_are_laid_out():
    pieces = pieces_of(sheets((0, 0, 0), (0, 0, 1)))

    piece, point = pieces.own_points

    assert sorted(set(piece.tolist())) == [0, 1]
    assert (pieces.moved(pieces.points[point], piece) == pieces.laid_out[0]).all()
