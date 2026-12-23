import numpy
import pytest

from wf_create.ui import strokes

ROUTE = numpy.array([(0.0, 0, 0), (1, 0, 0), (1, 1, 0)])
AWAY = numpy.array([(5.0, 0, 0), (6, 0, 0)])
WHITE = (1.0, 1.0, 1.0)


@pytest.fixture
def made(monkeypatch) -> list[int]:
    # There is no graphics card here: how many places went to it each time.
    sent = []

    def batch(_shader, _kind, columns):
        sent.append(len(columns["pos"]))
        return object()

    monkeypatch.setattr(strokes, "batch_for_shader", batch)
    monkeypatch.setattr(strokes, "_line_shader", lambda: None)
    monkeypatch.setattr(strokes, "_draw_line", lambda *_: None)
    return sent


def test_pieces_does_not_join_one_line_to_the_next():
    ends = strokes.pieces([ROUTE, AWAY]).reshape(-1, 2, 3)

    assert ends[:, :, 0].tolist() == [[0, 1], [1, 1], [5, 6]]


def test_guides_send_the_same_lines_to_the_card_once(made):
    guides = strokes.Guides()

    for _ in range(3):
        guides.draw([ROUTE, AWAY], WHITE, 1.0, 1.0)
        guides.draw([AWAY.copy()], WHITE, 1.0, 1.0)

    assert made == [6, 2]


def test_guides_send_lines_that_moved_again(made):
    guides, line = strokes.Guides(), ROUTE.copy()
    guides.draw([line], WHITE, 1.0, 1.0)
    line[0] = (0, 0, 1)

    guides.draw([line], WHITE, 1.0, 1.0)

    assert made == [4, 4]


def test_guides_without_lines_send_nothing(made):
    strokes.Guides().draw([], WHITE, 1.0, 1.0)

    assert made == []


def test_guides_let_go_of_lines_that_are_no_longer_drawn(made):
    guides = strokes.Guides()
    for step in range(100):
        guides.draw([ROUTE + step], WHITE, 1.0, 1.0)

    guides.draw([ROUTE], WHITE, 1.0, 1.0)

    assert len(made) == 101
