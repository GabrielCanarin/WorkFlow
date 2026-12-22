import pytest
from png_files import mask_bytes, packed, png_bytes

from wf_create.core.masks import Mask, mask_png, read_brightness, read_mask

_GRAY, _RGB, _GRAY_ALPHA, _RGBA = 0, 2, 4, 6
_CHANNELS = {_GRAY: 1, _RGB: 3, _GRAY_ALPHA: 2, _RGBA: 4}
# A wedge with a hole, so every row differs from its neighbours and a wrong filter shows.
_PICTURE = (
    "........",
    ".##.....",
    ".####...",
    ".##.###.",
    ".#######",
    "........",
)


def _filtered(filter_type: int, channels: int) -> bytes:
    # The picture as PNG scanlines, every row stored with the given filter.
    rows = [
        bytes(255 if c == "#" else 0 for c in line for _ in range(channels)) for line in _PICTURE
    ]
    out = bytearray()
    before = bytes(len(rows[0]))
    for row in rows:
        out.append(filter_type)
        for index, value in enumerate(row):
            left = row[index - channels] if index >= channels else 0
            up = before[index]
            corner = before[index - channels] if index >= channels else 0
            guess = {0: 0, 1: left, 2: up, 3: (left + up) // 2, 4: _paeth(left, up, corner)}
            out.append((value - guess[filter_type]) & 255)
        before = row
    return bytes(out)


def _paeth(left: int, up: int, corner: int) -> int:
    estimate = left + up - corner
    return min((left, up, corner), key=lambda value: abs(estimate - value))


def _picture_mask() -> Mask:
    rows = tuple(sum(1 << x for x, c in enumerate(line) if c == "#") for line in _PICTURE)
    return Mask(len(_PICTURE[0]), len(_PICTURE), rows)


def test_read_mask_marks_the_white_pixels_of_the_picture():
    mask = read_mask(mask_bytes(8, 6, (2, 1, 5, 4)))

    assert (mask.width, mask.height) == (8, 6)
    assert mask.area == 9
    assert mask.box == (2, 1, 5, 4)


@pytest.mark.parametrize("filter_type", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("color_type", [_GRAY, _RGB, _GRAY_ALPHA, _RGBA])
def test_read_mask_undoes_every_row_filter_of_every_8_bit_picture(filter_type, color_type):
    rows = _filtered(filter_type, _CHANNELS[color_type])

    assert read_mask(packed(8, 6, rows, color_type)) == _picture_mask()


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"not a picture", "not a PNG"),
        (packed(8, 6, b"", depth=16), "8 bit"),
        (packed(8, 6, b"", color_type=3), "8 bit"),
        (packed(8, 6, b"", interlace=1), "interlaced"),
        (packed(8, 6, b"\x00" * 10), "cut short"),
    ],
)
def test_read_mask_rejects_a_picture_it_cannot_read(data, message):
    with pytest.raises(ValueError, match=message):
        read_mask(data)


def test_an_empty_mask_has_no_area_and_no_box():
    mask = read_mask(mask_bytes(4, 4))

    assert mask.area == 0
    assert mask.box is None


def test_shared_is_how_much_of_two_masks_overlaps():
    left = read_mask(mask_bytes(8, 8, (0, 0, 4, 4)))
    right = read_mask(mask_bytes(8, 8, (2, 0, 6, 4)))

    assert left.shared(right) == pytest.approx(8 / 24)
    assert left.shared(left) == 1.0
    assert left.shared(read_mask(mask_bytes(8, 8))) == 0.0
    assert read_mask(mask_bytes(8, 8)).shared(read_mask(mask_bytes(8, 8))) == 0.0


def test_shared_needs_masks_of_one_size():
    with pytest.raises(ValueError, match="8x8 and 4x4"):
        read_mask(mask_bytes(8, 8)).shared(read_mask(mask_bytes(4, 4)))


def _drawn(*lines: str) -> Mask:
    rows = tuple(sum(1 << x for x, c in enumerate(line) if c == "#") for line in lines)
    return Mask(len(lines[0]), len(lines), rows)


def test_grown_spreads_a_mask_in_every_direction_and_stops_at_the_frame():
    dot = _drawn(
        "#....",
        ".....",
        "...#.",
        ".....",
    )

    assert dot.grown(1) == _drawn(
        "##...",
        "#####",
        "..###",
        "..###",
    )
    assert dot.grown(0) == dot


def test_shrunk_peels_the_edge_of_a_mask():
    block = _drawn(
        ".....",
        ".###.",
        ".###.",
        ".###.",
        "....#",
    )

    assert block.shrunk(1) == _drawn(
        ".....",
        ".....",
        "..#..",
        ".....",
        ".....",
    )


def test_filled_closes_what_lies_between_the_pieces_of_a_mask_and_nothing_beyond():
    pieces = _drawn(
        ".#...#.",
        ".#...#.",
        ".......",
        "...#...",
    )
    line = _drawn(
        "#....",
        ".#...",
        "..#..",
        "...#.",
    )

    assert pieces.filled() == _drawn(
        ".#####.",
        ".#####.",
        ".......",
        "...#...",
    )
    assert line.filled() == line


def test_filled_closes_a_gap_between_a_piece_above_and_one_below():
    assert _drawn(".##.", "....", ".#..").filled() == _drawn(".##.", ".#..", ".#..")


def test_enlarged_draws_each_pixel_as_a_square():
    mask = Mask(2, 2, (0b01, 0b10))

    enlarged = mask.enlarged(2)

    assert enlarged == Mask(4, 4, (0b0011, 0b0011, 0b1100, 0b1100))


def test_minus_takes_the_other_mask_off():
    assert _drawn("###.", "###.").minus(_drawn(".###", "....")) == _drawn("#...", "###.")


def test_joined_is_on_where_either_mask_is():
    assert _drawn("##..", "....").joined(_drawn(".#.#", "...#")) == _drawn("##.#", "...#")


def test_pieces_are_the_groups_of_pixels_that_touch_biggest_first():
    mask = _drawn(
        "##.....",
        "##...#.",
        "..#..##",
        ".......",
        "......#",
    )

    pieces = mask.pieces()

    assert pieces == [
        _drawn("##.....", "##.....", "..#....", ".......", "......."),
        _drawn(".......", ".....#.", ".....##", ".......", "......."),
        _drawn(".......", ".......", ".......", ".......", "......#"),
    ]


def test_pieces_of_an_empty_mask_are_none():
    assert _drawn("...", "...").pieces() == []


def test_read_brightness_is_the_mean_of_the_colors_of_each_pixel():
    data = png_bytes(4, 2, (1, 0, 3, 1), color=(30, 60, 90))

    assert read_brightness(data) == (bytes((255, 60, 60, 255)), bytes((255,) * 4))


@pytest.mark.parametrize("filter_type", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("color_type", [_GRAY, _RGB, _GRAY_ALPHA, _RGBA])
def test_read_brightness_undoes_every_row_filter_of_every_8_bit_picture(filter_type, color_type):
    rows = _filtered(filter_type, _CHANNELS[color_type])

    brightness = read_brightness(packed(8, 6, rows, color_type))

    assert brightness == tuple(bytes(255 if c == "#" else 0 for c in line) for line in _PICTURE)


def test_read_brightness_of_a_gray_picture_leaves_its_alpha_out():
    rows = b"".join(b"\x00" + bytes((100, 255) * 3) for _ in range(2))

    assert read_brightness(packed(3, 2, rows, _GRAY_ALPHA)) == (bytes((100,) * 3),) * 2


def test_mask_png_is_read_back_as_the_same_mask():
    assert read_mask(mask_png(_picture_mask())) == _picture_mask()


def test_inverted_turns_every_pixel_of_the_frame_over():
    mask = read_mask(mask_bytes(8, 4, (2, 1, 5, 3)))

    flipped = mask.inverted()

    assert flipped.area == 8 * 4 - mask.area
    assert flipped.shared(mask) == 0.0
    assert flipped.inverted() == mask


def test_overlap_counts_the_pixels_two_masks_share():
    left = read_mask(mask_bytes(8, 4, (0, 0, 4, 4)))
    middle = read_mask(mask_bytes(8, 4, (2, 1, 6, 3)))

    assert left.overlap(middle) == middle.overlap(left) == 4
    assert left.overlap(left.inverted()) == 0
