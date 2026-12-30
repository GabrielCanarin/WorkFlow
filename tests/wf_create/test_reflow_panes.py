import numpy
import pytest
from surface_shapes import flat, plate

from wf_create.reflow import panes as panes_module
from wf_create.reflow.faults import faults
from wf_create.reflow.panes import _SHALLOWER, Panes, _behind, _inwards
from wf_create.reflow.pieces import Pieces
from wf_create.reflow.quad_mesh import QuadMesh, edge_uses
from wf_create.services.surface_topology import face_normals, halves, quad_vertex_normals

# A quad of these shapes is about one unit long.
SIDE = 10
THIN = 0.05


def together(*meshes) -> Pieces:
    first = numpy.cumsum([0, *(len(points) for points, _ in meshes)])
    points = numpy.concatenate([points for points, _ in meshes])
    faces = [faces + start for (_, faces), start in zip(meshes, first, strict=False)]
    return Pieces(points, numpy.concatenate(faces), 3 * SIDE**2, None)


def moved(mesh, by, scale=(1, 1, 1)):
    points, faces = mesh
    faces = faces if numpy.prod(scale) > 0 else faces[:, ::-1]
    return points * scale + by, faces


def sheet(height: float = -10.0):
    return moved(flat(SIDE, SIDE), (0, 0, height))


def squares(across: int = SIDE, along: int = SIDE) -> QuadMesh:
    points, triangles = flat(across, along)
    half = len(triangles) // 2
    return QuadMesh(points, numpy.concatenate((triangles[:half], triangles[half:, 2:]), axis=1))


def test_panes_are_plates_of_two_walls_that_nearly_touch():
    panes = Panes(together(plate(), sheet()))

    points, triangles = panes.one_wall

    assert panes
    normals, areas = face_normals(points, triangles)
    assert areas.sum() == pytest.approx(2 * SIDE**2)
    assert sorted(numpy.unique(points[:, 2])) == [-10, 0]
    assert (normals[:, 2] > 0.9).all()


@pytest.mark.parametrize("thick", [0.6, 2.0])
def test_panes_are_not_plates_with_room_inside(thick):
    pieces = together(plate(thick), sheet())

    panes = Panes(pieces)

    assert not panes
    assert len(panes.one_wall[1]) == len(pieces.triangles)


def test_panes_are_not_sheets_above_each_other():
    assert not Panes(together(sheet(), sheet(-10 + THIN)))


def test_panes_with_split_seams_are_found():
    points, faces = plate()
    apart = points[faces].reshape(-1, 3), numpy.arange(faces.size).reshape(-1, 3)

    assert Panes(together(apart, sheet()))


def test_panes_keep_the_wall_that_looks_out_on_both_sides():
    # Two flat windows that stand on the left and on the right.
    points, faces = plate()
    window = points[:, [2, 0, 1]], faces
    pieces = together(moved(window, (6, 0, 0)), moved(window, (-6, 0, 0), (-1, 1, 1)), sheet())

    points, _ = Panes(pieces).one_wall

    assert points[:, 0].min() == pytest.approx(-6)
    x = points[numpy.abs(points[:, 0]) > 5][:, 0] if len(points) else points
    assert numpy.isin(numpy.round(numpy.abs(x), 6), [6, *range(5, 11)]).all()


def standing_in_the_middle():
    # A fin with one wall on the left and the other on the right.
    points, faces = plate()
    return points[:, [2, 0, 1]] + (THIN / 2, 0, 0), faces


def test_panes_of_two_alike_sides_are_not_plates_that_stand_between_them():
    # Its walls are each other's image already: a copy of one would lie on the other.
    pieces = together(standing_in_the_middle(), moved(sheet(), (-SIDE / 2, 0, 0)))

    assert len(Panes(pieces)) == 1
    assert not Panes(pieces, alike=True)


def test_panes_of_two_alike_sides_are_plates_that_reach_over_both():
    level = moved(plate(), (-SIDE / 2, 0, 0))

    assert len(Panes(together(level, sheet()), alike=True)) == 1


def test_panes_count_the_quads_of_the_walls_that_come_later():
    pieces = together(plate(), sheet())
    panes, asked = Panes(pieces), 400

    count = panes.count(asked)

    side = numpy.sqrt(2 * SIDE**2 / count)
    assert 3 * SIDE**2 / side**2 + 4 * SIDE / side == pytest.approx(asked, rel=0.02)


def closed_plate(across: int = SIDE, along: int = SIDE, thick: float = THIN) -> QuadMesh:
    pieces = together(plate(thick, across, along), sheet())
    return Panes(pieces).closed(squares(across, along))


@pytest.mark.parametrize(("across", "along"), [(SIDE, SIDE), (1, 3 * SIDE), (2, SIDE), (1, 6)])
def test_panes_closed_have_two_walls_and_nothing_wrong(across, along):
    made = closed_plate(across, along)

    assert len(made.quads) == 2 * across * along + 2 * (across + along)
    assert (edge_uses(made.quads)[1] == 2).all()
    assert not faults(made).any()
    normals, areas = face_normals(made.points, halves(made.quads))
    upwards = areas * normals[:, 2]
    assert upwards.sum() == pytest.approx(0)
    assert upwards[upwards > 0].sum() == pytest.approx(across * along)
    assert sorted(numpy.unique(numpy.round(made.points[:, 2], 6))) == [-THIN, 0]


def test_panes_closed_of_a_plate_that_looks_inwards_look_inwards_too():
    points, faces = plate()
    panes = Panes(together((points, faces[:, ::-1]), sheet()))
    walls, triangles = panes.one_wall
    above = walls[triangles][:, :, 2].mean(axis=1) > -5
    upwards = face_normals(walls, triangles)[0][above, 2].mean()
    laid = squares() if upwards > 0 else QuadMesh(squares().points, squares().quads[:, ::-1])
    laid.points[:, 2] = walls[triangles][above][:, :, 2].mean()

    made = panes.closed(laid)

    assert len(made.quads) == 2 * SIDE**2 + 4 * SIDE
    assert not faults(made).any()
    assert sorted(numpy.unique(numpy.round(made.points[:, 2], 6))) == [-THIN, 0]
    corners = made.points[halves(made.quads)] - made.points.mean(axis=0)
    assert numpy.linalg.det(corners).sum() < 0


def test_panes_closed_leave_quads_that_are_on_both_walls_already_as_they_are():
    both_walls = closed_plate()

    made = Panes(together(plate(), sheet())).closed(both_walls)

    assert made.quads.tolist() == both_walls.quads.tolist()


def test_panes_closed_leave_the_other_pieces_as_they_are():
    pieces = together(plate(), sheet())
    points, quads = squares().points, squares().quads
    both = QuadMesh(
        numpy.concatenate((points, points - (0, 0, 10))), numpy.concatenate((quads, quads + 121))
    )

    made = Panes(pieces).closed(both)

    assert (made.points[: len(both.points)] == both.points).all()
    assert (made.quads[: len(both.quads)] == both.quads).all()
    assert (made.points[:, 2] < -1).sum() == 121


def test_panes_closed_keep_quads_that_reach_beyond_the_wall_apart():
    wide = squares()
    wide.points[:, :2] = (wide.points[:, :2] - SIDE / 2) * 1.2 + SIDE / 2

    made = Panes(together(plate(), sheet())).closed(wide)

    assert not faults(made).any()


def test_panes_closed_share_the_border_where_the_walls_meet():
    # A lens: flat above, and a little deeper towards the middle below.
    points, triangles = flat(SIDE, SIDE)
    bulge = THIN * numpy.minimum(1, 2 * numpy.sin(points[:, :2] / SIDE * numpy.pi).prod(axis=1))
    under = points - bulge[:, None] * (0, 0, 1)
    lens = (
        numpy.concatenate((points, under)),
        numpy.concatenate((triangles, triangles[:, ::-1] + len(points))),
    )

    made = Panes(together(lens, sheet())).closed(squares())

    assert len(made.quads) == 2 * SIDE**2
    assert len(made.points) == 121 + 81
    assert not faults(made).any()


def test_inwards_goes_behind_every_quad_round_a_sharp_bend():
    # Wide quads, and narrow ones that go back under them.
    away = numpy.array([(-1, 0), (0, 0), (-0.1, -0.17)])
    points = numpy.array([(x, y, z) for x, z in away for y in range(3)], dtype=float)
    quads = numpy.array([(i, i + 3, i + 4, i + 1) for i in (0, 1, 3, 4)])
    normals = face_normals(points, quads[:, :3])[0]

    def in_front(ways):
        return (numpy.einsum("ni,nki->nk", normals, ways[quads]) >= 0).any()

    assert in_front(-quad_vertex_normals(points, quads))
    assert not in_front(_inwards(points, quads))


def test_behind_stays_clear_of_a_wall_that_comes_back():
    # A sheet folded back over itself, less far apart than the plate is thick.
    away = [(0, 0), (1, 0), (2, 0.15), (1, 0.3), (0, 0.3)]
    points = numpy.array([(x, y, z) for x, z in away for y in (0, 1)], dtype=float)
    laid = numpy.array([(i + 1, i + 3, i + 2, i) for i in range(0, 8, 2)])
    closed = numpy.concatenate((laid, laid[:, [0, 3, 2, 1]] + len(points)))

    copies = _behind(points, closed, len(laid), numpy.full(len(points), 0.4))

    whole = QuadMesh(numpy.concatenate((points, copies)), closed)
    assert not faults(whole, points).crossings


def test_behind_uses_the_last_place_it_tried(monkeypatch):
    # Whatever is tried goes through the other wall.
    points, quads = squares(1, 1).points, squares(1, 1).quads
    closed = numpy.concatenate((quads, quads[:, ::-1] + len(points)))
    monkeypatch.setattr(panes_module, "crossing_quads", lambda _: [(0, 1)])

    copies = _behind(points, closed, 1, numpy.full(len(points), 0.32))

    assert copies[:, 2] == pytest.approx(-0.32 / 2**_SHALLOWER)


def with_a_pocket(deep: float):
    # A sixth of the wall below lies deeper than the rest.
    points, faces = plate()
    inside = (numpy.abs(points[:, :2] - SIDE / 2) <= 1).all(axis=1) & (points[:, 2] < 0)
    points[inside, 2] = -deep
    return points, faces


@pytest.mark.parametrize("deep", [0.3, 0.6])
def test_panes_are_not_plates_with_a_deep_pocket(deep):
    assert not Panes(together(with_a_pocket(deep), sheet()))


def test_panes_are_not_plates_with_teeth_below():
    # The walls are near each other everywhere, but the lower one is too steep to face the other.
    points, faces = plate(THIN, 10 * SIDE, 4)
    teeth = 0.25 * (points[:, 0] % 2) * (points[:, 2] < 0)
    points = points * (0.1, SIDE / 4, 1) - teeth[:, None] * (0, 0, 1)

    assert not Panes(together((points, faces), sheet()))


def test_panes_keep_what_stands_on_the_wall_with_quads():
    points, faces = plate()
    knob = numpy.flatnonzero((points == (SIDE / 2, SIDE / 2, 0)).all(axis=1))
    points[knob, 2] = 0.8

    walls, triangles = Panes(together((points, faces), sheet())).one_wall

    assert walls[:, 2].max() == pytest.approx(0.8)
    assert face_normals(walls, triangles)[1].sum() > 2 * SIDE**2


def test_panes_closed_stay_open_where_the_plate_gets_thin():
    # Nine times as thick at one end as at the other.
    points, faces = plate()
    below = points[:, 2] < 0
    points[below, 2] = -THIN * (0.2 + 1.6 * points[below, 0] / SIDE)

    made = Panes(together((points, faces), sheet())).closed(squares())

    copied = made.points[121:]
    assert len(copied) == 121
    assert copied[:, 2].max() < -THIN / 3
    assert not faults(made).any()


def test_panes_closed_put_no_two_quads_on_the_same_corners():
    # A lens so narrow that every vertex of its quads is on the border where the walls meet.
    points, triangles = flat(8, 80)
    points = points / (8, 8, 1)
    to_the_end = numpy.minimum(1, SIDE - numpy.abs(2 * points[:, 1:2] - SIDE))
    under = points - THIN * numpy.sin(points[:, :1] * numpy.pi) * to_the_end * (0, 0, 1)
    faces = numpy.concatenate((triangles, triangles[:, ::-1] + len(points)))
    lens = numpy.concatenate((points, under)), faces

    made = Panes(Pieces(*lens, 20, None)).closed(squares(1, SIDE))

    corners = numpy.sort(made.quads, axis=1)
    assert len(made.quads) > SIDE
    assert len(numpy.unique(corners, axis=0)) == len(corners)
