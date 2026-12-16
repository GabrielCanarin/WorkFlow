import pytest

from wf_create.core.wiring import (
    DROP_TOP,
    FOOT,
    HEADER,
    ROW,
    Box,
    SocketHit,
    card_at,
    matching_socket,
    new_card_location,
    socket_at,
    socket_point,
    wire_points,
)

IMAGE = "Image"
MESH = "Mesh"
PARTS = "Parts"


def card(left: float = 0.0, top: float = 0.0, outputs=(), inputs=()) -> Box:
    return Box(left, top - 200.0, left + 240.0, top, tuple(outputs), tuple(inputs))


def test_outputs_sit_in_rows_under_the_header_on_the_right_edge():
    box = card(outputs=(IMAGE, MESH))

    assert socket_point(box, True, 0, 1.0) == (240.0, -HEADER)
    assert socket_point(box, True, 1, 2.0) == (240.0, -(HEADER + ROW) * 2.0)


def test_inputs_sit_in_rows_at_the_foot_on_the_left_edge():
    box = card(inputs=(IMAGE, MESH))

    assert socket_point(box, False, 1, 1.0) == (0.0, -200.0 + FOOT)
    assert socket_point(box, False, 0, 1.0) == (0.0, -200.0 + FOOT + ROW)


def test_socket_at_finds_an_output_near_the_right_edge():
    boxes = [card(outputs=(IMAGE,), inputs=(PARTS,))]

    assert socket_at(boxes, (250.0, -HEADER - 4.0), 1.0) == SocketHit(0, True, 0)


def test_socket_at_finds_an_input_near_the_left_edge():
    boxes = [card(left=500.0, outputs=(MESH,), inputs=(IMAGE,))]

    assert socket_at(boxes, (510.0, -200.0 + FOOT), 1.0) == SocketHit(0, False, 0)


def test_socket_at_misses_the_middle_of_a_card_and_empty_space():
    boxes = [card(outputs=(IMAGE,), inputs=(IMAGE,))]

    assert socket_at(boxes, (120.0, -HEADER), 1.0) is None
    assert socket_at(boxes, (900.0, -HEADER), 1.0) is None


def test_socket_at_scales_with_the_interface():
    boxes = [card(outputs=(IMAGE,))]

    assert socket_at(boxes, (240.0, -HEADER * 2.0), 2.0) == SocketHit(0, True, 0)
    assert socket_at(boxes, (240.0, -HEADER * 2.0), 1.0) is None


def test_card_at_prefers_the_card_drawn_last():
    boxes = [card(), card(left=100.0)]

    assert card_at(boxes, (150.0, -50.0), 1.0) == 1
    assert card_at(boxes, (50.0, -50.0), 1.0) == 0
    assert card_at(boxes, (600.0, -50.0), 1.0) is None


def test_matching_socket_picks_the_kind_nearest_the_mouse():
    box = card(outputs=(IMAGE, MESH, IMAGE))

    assert matching_socket(box, IMAGE, True, (240.0, -HEADER - 2 * ROW), 1.0) == 2
    assert matching_socket(box, MESH, True, (240.0, 0.0), 1.0) == 1
    assert matching_socket(box, PARTS, True, (240.0, 0.0), 1.0) is None
    assert matching_socket(box, IMAGE, False, (0.0, 0.0), 1.0) is None


@pytest.mark.parametrize(
    ("from_output", "expected"),
    [(True, (100.0, 50.0 + DROP_TOP)), (False, (-140.0, 50.0 + DROP_TOP))],
)
def test_a_new_card_grows_away_from_the_wire(from_output, expected):
    assert new_card_location((200.0, 100.0), 480.0, from_output, 2.0) == expected


def test_wire_points_run_from_start_to_end_leaving_sideways():
    points = wire_points((0.0, 0.0), (200.0, -100.0), steps=8)

    assert len(points) == 9
    assert points[0] == pytest.approx((0.0, 0.0))
    assert points[-1] == pytest.approx((200.0, -100.0))
    assert points[1][0] > 0.0
    assert abs(points[1][1]) < abs(points[1][0])
