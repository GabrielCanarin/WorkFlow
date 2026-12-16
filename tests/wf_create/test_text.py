import pytest

from wf_create.core.text import wrap_lines


def test_wrap_lines_keeps_a_short_message_on_one_line():
    assert wrap_lines("Tick a map.", 240.0) == ["Tick a map."]


def test_wrap_lines_splits_a_long_message_at_words_to_fit_the_width():
    text = "Generate a mesh on the wired 3D card first."

    lines = wrap_lines(text, 240.0)

    assert len(lines) == 2
    assert " ".join(lines) == text
    assert all(len(line) <= 30 for line in lines)


def test_wrap_lines_gives_one_empty_line_for_empty_text():
    assert wrap_lines("", 240.0) == [""]


def test_wrap_lines_rejects_a_card_without_width():
    with pytest.raises(ValueError, match="got 0"):
        wrap_lines("x", 0.0)
