import pytest
from png_files import DARK, SKIN, centered, png_bytes, write_png

from wf_create.core.part_checks import Stats, failed, read_png, stats
from wf_create.core.part_prompts import Kind, Subject

WITCH = Subject("witch", Kind.PERSON)
CAR = Subject("car", Kind.OBJECT)


def clean(skin: float = 0.0) -> Stats:
    return Stats(foreground=0.3, edge=0.0, skin=skin)


@pytest.mark.parametrize("filter_type", [0, 1])
def test_read_png_returns_the_rgb_pixels(tmp_path, filter_type):
    path = write_png(tmp_path / "a.png", 4, 2, (1, 0, 2, 1), filter_type=filter_type)

    pixels = read_png(path)

    assert (pixels.width, pixels.height) == (4, 2)
    assert pixels.rgb[3:6] == bytes(DARK)
    assert pixels.rgb[:3] == b"\xff\xff\xff"


def test_read_png_refuses_another_file(tmp_path):
    path = tmp_path / "a.png"
    path.write_bytes(b"GIF89a")

    with pytest.raises(ValueError, match="Not a PNG"):
        read_png(path)


def test_read_png_refuses_a_16_bit_file(tmp_path):
    data = bytearray(png_bytes(2, 2))
    data[24] = 16
    path = tmp_path / "a.png"
    path.write_bytes(bytes(data))

    with pytest.raises(ValueError, match="Unsupported PNG"):
        read_png(path)


def test_stats_of_a_part_in_the_middle(tmp_path):
    result = stats(read_png(write_png(tmp_path / "a.png", 16, 16, centered())))

    assert result.foreground == pytest.approx(0.25)
    assert result.edge == 0.0
    assert result.skin == 0.0


def test_stats_sees_a_part_touching_the_border(tmp_path):
    result = stats(read_png(write_png(tmp_path / "a.png", 16, 16, (0, 4, 8, 12))))

    assert result.edge == pytest.approx(0.5)


def test_stats_counts_skin_coloured_pixels(tmp_path):
    result = stats(read_png(write_png(tmp_path / "a.png", 16, 16, centered(), SKIN)))

    assert result.skin == pytest.approx(1.0)


def test_stats_of_a_blank_picture(tmp_path):
    result = stats(read_png(write_png(tmp_path / "a.png", 8, 8)))

    assert result.foreground == 0.0
    assert result.skin == 0.0


def test_failed_flags_blank_and_cut_pictures():
    images = [clean(), Stats(0.0, 0.0, 0.0), Stats(0.3, 0.2, 0.0)]

    assert failed("Hat", WITCH, images) == [1, 2]


def test_failed_flags_skin_only_against_the_other_variations():
    assert failed("Dress", WITCH, [clean(0.047), clean(0.008)]) == [0]
    assert failed("Staff", WITCH, [clean(0.17), clean(0.18)]) == []


def test_failed_skips_skin_on_a_lone_variation_objects_and_the_body():
    assert failed("Dress", WITCH, [clean(0.3)]) == []
    assert failed("Glass", CAR, [clean(0.0), clean(0.1)]) == []
    assert failed("Body", WITCH, [clean(0.0), clean(0.5)]) == []
