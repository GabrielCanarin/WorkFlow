import threading

import numpy
import pytest
from surface_shapes import cube, flat

from wf_create.core.quads import QuadMesh
from wf_create.runtime.programs import ProgramError
from wf_create.runtime.trace_pieces import (
    LEFT_OUT,
    Traced,
    covers,
    crease_sides,
    pieces_of,
    place_pieces,
    read_traced,
    rebuild_pieces,
    write_traced,
)


def two_cubes(second: float = 1.0) -> tuple[numpy.ndarray, numpy.ndarray]:
    box = cube(4)
    points = numpy.concatenate((box.points, second * box.points + (5, 0, 0)))
    return points, numpy.concatenate((box.triangles, box.triangles + len(box.points)))


def traced_cubes(second: float = 1.0) -> Traced:
    points, triangles = two_cubes(second)
    half = len(triangles) // 2
    return Traced(
        points,
        triangles,
        numpy.repeat((0, 1), half),
        [[0, 1, 2], [len(points) // 2, len(points) - 1, len(points) - 2]],
        numpy.array([(0, 1), (half, 2)]),
        numpy.array([3, len(points) - 1]),
    )


def test_pieces_of_tells_the_loose_parts_apart():
    points, triangles = two_cubes()

    pieces = pieces_of(triangles, len(points))

    assert numpy.bincount(pieces).tolist() == [len(triangles) // 2] * 2


def test_crease_sides_of_a_cube_lie_on_its_edges():
    box = cube(4)

    sides = crease_sides(box.points, box.triangles)

    ends = [box.triangles[face][[corner, (corner + 1) % 3]] for _, face, corner in sides]
    assert len(sides) == 12 * 4
    # Two coordinates of an edge of the cube are at the end.
    assert all((numpy.abs(box.points[pair].sum(axis=0)) == 2).sum() == 2 for pair in ends)


def test_crease_sides_of_a_flat_sheet_are_none():
    assert crease_sides(*flat(4, 4)) == []


def test_covers_only_what_keeps_its_surface():
    points, triangles = flat(10, 10)

    assert covers((points, triangles), (points, triangles))
    assert not covers((points, triangles[:-10]), (points, triangles))


def test_rebuild_pieces_gives_each_its_share_and_leaves_nothing_behind(tmp_path):
    shares = {}
    lock = threading.Lock()

    def rebuild(at, points, triangles, share):
        assert at.is_dir()
        with lock:
            shares[round(float(points[:, 0].mean()))] = share
        return points, triangles

    points, triangles = rebuild_pieces(*two_cubes(0.5), 1_000, rebuild, tmp_path / "pieces")

    assert shares == {0: 800, 5: 200}
    assert len(triangles) == len(two_cubes()[1])
    assert numpy.bincount(pieces_of(triangles, len(points))).size == 2
    assert not (tmp_path / "pieces").exists()


def test_rebuild_pieces_keeps_the_one_that_fails_as_it_was(tmp_path):
    def rebuild(_at, points, triangles, _share):
        if points[:, 0].mean() > 1:
            raise ProgramError("Lost its way.")
        return points, triangles[:4]

    _, triangles = rebuild_pieces(*two_cubes(), 1_000, rebuild, tmp_path / "pieces")

    assert len(triangles) == 4 + len(two_cubes()[1]) // 2
    assert "Lost its way." in (tmp_path / LEFT_OUT).read_text(encoding="utf-8")


def test_traced_files_come_back_as_they_were(tmp_path):
    given = traced_cubes()

    write_traced(tmp_path, given)
    found = read_traced(tmp_path)

    assert found.points == pytest.approx(given.points, abs=1e-8)
    assert found.corners == given.corners
    for name in ("triangles", "patches", "sharp", "sharp_corners"):
        assert (getattr(found, name) == getattr(given, name)).all()


def test_place_pieces_shares_the_quads_by_area_and_numbers_them_on(tmp_path):
    asked = {}

    def fill(_at, piece: Traced, quads: int) -> QuadMesh:
        # What belongs to the piece is numbered from its own first point.
        assert piece.triangles.max() < len(piece.points)
        assert len(piece.corners) == 1
        asked[round(float(piece.points[:, 0].mean()))] = quads
        return QuadMesh(tuple(map(tuple, piece.points[:4].tolist())), ((0, 1, 2, 3),))

    made = place_pieces(traced_cubes(0.5), 100, fill, tmp_path / "pieces")

    assert asked == {0: 80, 5: 20}
    assert sorted(made.faces) == [(0, 1, 2, 3), (4, 5, 6, 7)]
    assert len(made.vertices) == 8


def test_place_pieces_where_nothing_can_be_filled_raises(tmp_path):
    def fill(_at, _piece, _quads) -> QuadMesh:
        raise ProgramError("No way.")

    with pytest.raises(ProgramError, match="could not place"):
        place_pieces(traced_cubes(), 100, fill, tmp_path / "pieces")


def test_place_pieces_tells_which_one_was_left_out(tmp_path):
    def fill(_at, piece: Traced, _quads) -> QuadMesh:
        if piece.points[:, 0].mean() > 1:
            raise ProgramError("Lost its way.")
        return QuadMesh(tuple(map(tuple, piece.points[:4].tolist())), ((0, 1, 2, 3),))

    made = place_pieces(traced_cubes(), 100, fill, tmp_path / "pieces")

    assert len(made.faces) == 1
    told = (tmp_path / LEFT_OUT).read_text(encoding="utf-8").splitlines()
    assert told == [f"not filled, {len(two_cubes()[1]) // 2} triangles: Lost its way."]


def test_place_pieces_on_a_full_disk_stops(tmp_path):
    def fill(_at, _piece, _quads) -> QuadMesh:
        raise OSError("No space left on device")

    with pytest.raises(OSError, match="No space"):
        place_pieces(traced_cubes(), 100, fill, tmp_path / "pieces")
