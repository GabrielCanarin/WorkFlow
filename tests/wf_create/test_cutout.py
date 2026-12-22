import pytest
from png_files import mask_bytes

from wf_create.core.cutout import (
    EVERY,
    ONE,
    Spot,
    crossed,
    find_spot,
    in_front,
    in_pieces,
    in_shadow,
    mostly_hidden,
    own_pixels,
    pick_outline,
    redrawn,
    slits,
)
from wf_create.core.masks import Mask, read_mask


def _box_mask(box: tuple[int, int, int, int] | None, size: int = 256) -> Mask:
    return read_mask(mask_bytes(size, size, box))


def _two_boxes(first: tuple[int, int, int, int], second: tuple[int, int, int, int]) -> Mask:
    rows = zip(_box_mask(first).rows, _box_mask(second).rows, strict=True)
    return Mask(256, 256, tuple(a | b for a, b in rows))


def test_find_spot_is_the_square_around_the_mask_in_frame_pixels():
    spot = find_spot(_box_mask((100, 50, 150, 150)), 1024)

    assert spot == Spot(area=5000, region=(220, 120, 560))


@pytest.mark.parametrize("box", [None, (10, 10, 14, 14)])
def test_find_spot_of_nothing_or_a_speck_is_none(box):
    assert find_spot(_box_mask(box), 1024) is None


def test_pick_outline_trusts_the_sharp_one_while_it_agrees_with_the_rough_one():
    rough = _box_mask((60, 60, 160, 160))

    assert pick_outline(_box_mask((62, 62, 158, 160)), rough) == 0
    # A sharp outline that lost a third of the part is not the part.
    assert pick_outline(_box_mask((60, 60, 160, 120)), rough) == 1
    assert pick_outline(_box_mask(None), rough) == 1


def test_pick_outline_of_two_specks_is_none():
    speck = _box_mask((10, 10, 16, 16))

    assert pick_outline(speck, speck) is None


def test_redrawn_is_the_gaps_and_a_rim_around_the_part_never_its_own_pixels():
    pieces = _two_boxes((40, 100, 80, 140), (160, 100, 200, 140))

    lock = redrawn(pieces)

    def white(x: int, y: int) -> bool:
        return bool(lock.rows[y] >> x & 1)

    assert not white(60, 120)
    assert white(120, 120)
    assert white(40, 100)
    assert white(34, 120)
    assert white(120, 146)
    assert not white(20, 120)
    assert not white(120, 160)


def _white(lock: Mask, x: int, y: int) -> bool:
    return bool(lock.rows[y] >> x & 1)


def test_redrawn_is_everywhere_but_the_part_when_most_of_it_is_hidden():
    # Two slivers of a shield behind a body: the visible outline says little about its shape.
    slivers = _two_boxes((40, 100, 50, 140), (190, 100, 200, 140))

    lock = redrawn(slivers)

    assert _white(lock, 120, 20)
    assert _white(lock, 5, 250)
    assert not _white(lock, 45, 120)


def test_mostly_hidden_is_a_part_that_shows_little_of_the_area_it_spans():
    slivers = _two_boxes((40, 100, 50, 140), (190, 100, 200, 140))

    assert mostly_hidden(slivers)
    assert not mostly_hidden(_box_mask((40, 100, 200, 140)))


def test_redrawn_is_everywhere_but_the_part_when_the_editor_is_free():
    lock = redrawn(_box_mask((40, 100, 200, 140)), free=True)

    assert _white(lock, 120, 20)
    assert not _white(lock, 120, 120)


def _lit(*boxes: tuple[tuple[int, int, int, int], int], size: int = 256) -> tuple[bytes, ...]:
    # The brightness of a cut-out on white: each box at its own brightness.
    rows = []
    for y in range(size):
        row = bytearray([255] * size)
        for (left, top, right, bottom), value in boxes:
            if top <= y < bottom:
                row[left:right] = bytes([value] * (right - left))
        rows.append(bytes(row))
    return tuple(rows)


_TAIL = (40, 100, 140, 160)
_ROOT = (160, 100, 180, 160)


def test_in_shadow_is_a_piece_apart_from_the_biggest_one_and_far_darker():
    # The root of a fox's tail shows between her legs, in their shadow.
    part = _two_boxes(_TAIL, _ROOT)

    shaded = in_shadow(part, _lit((_TAIL, 150), (_ROOT, 50)))

    assert shaded == _box_mask(_ROOT)


def test_in_shadow_is_nothing_when_the_pieces_are_about_as_bright():
    # The two halves of an axe's blade split by its handle.
    part = _two_boxes(_TAIL, _ROOT)

    shaded = in_shadow(part, _lit((_TAIL, 150), (_ROOT, 110)))

    assert shaded.area == 0


def test_in_shadow_is_nothing_for_a_part_in_one_piece():
    part = _box_mask((40, 100, 180, 160))

    shaded = in_shadow(part, _lit(((40, 100, 180, 160), 150), ((160, 100, 180, 160), 20)))

    assert shaded.area == 0


_BRIM = (40, 100, 200, 160)


def test_crossed_is_the_edge_of_the_part_along_what_lay_over_it():
    # A lock of hair falls over the brim of a hat: SAM cuts the brim along a ragged line there.
    lock_of_hair = (110, 60, 140, 200)
    brim = _box_mask(_BRIM).minus(_box_mask(lock_of_hair))

    edge = crossed(brim, _lit((_BRIM, 40), (lock_of_hair, 200)))

    assert _white(edge, 108, 130)
    assert _white(edge, 141, 130)
    assert not _white(edge, 90, 130)


def test_crossed_is_nothing_where_the_part_only_meets_the_background():
    edge = crossed(_box_mask(_BRIM), _lit((_BRIM, 40)))

    assert edge.area == 0


def test_crossed_leaves_a_thin_part_whole():
    # A staff in a hand is thinner than the edge itself: drawn again, nothing of it would be kept.
    staff = (100, 20, 106, 240)
    hand = (106, 100, 140, 130)

    edge = crossed(_box_mask(staff), _lit((staff, 40), (hand, 180)))

    assert edge.area == 0


def test_crossed_is_nothing_beside_a_faint_line():
    # The soft edge of the subject is a pixel of gray around the part, not something over it.
    outline = (39, 99, 201, 100)

    edge = crossed(_box_mask(_BRIM), _lit((_BRIM, 40), (outline, 200)))

    assert edge.area == 0


def _nothing() -> Mask:
    return _box_mask(None)


def test_own_pixels_are_all_of_a_part_nothing_crossed_and_the_white_around_it():
    # The tears, scratches and vines the picture draws on a part are its own.
    kept = own_pixels(_box_mask(_BRIM), _lit((_BRIM, 40)), _nothing())

    assert kept == _nothing().inverted()


def test_own_pixels_leave_out_what_crossed_the_part_and_the_ragged_edge_beside_it():
    lock_of_hair = (110, 60, 140, 200)
    brim = _box_mask(_BRIM).minus(_box_mask(lock_of_hair))

    kept = own_pixels(brim, _lit((_BRIM, 40), (lock_of_hair, 200)), _nothing())

    assert not _white(kept, 125, 130)
    assert not _white(kept, 108, 130)
    assert _white(kept, 90, 130)


def test_own_pixels_leave_out_a_thread_across_the_part():
    # Left in, a strand of hair over a hat would stay as a white line through it.
    strand = (118, 60, 121, 200)
    brim = _box_mask(_BRIM).minus(_box_mask(strand))

    kept = own_pixels(brim, _lit((_BRIM, 40), (strand, 200)), _nothing())

    assert not _white(kept, 119, 130)


def test_own_pixels_keep_the_white_over_a_thread_loose_beside_the_part():
    # A thread that hangs from the brim is no part of the hat, so it goes without a drawing.
    thread = (100, 162, 103, 200)

    kept = own_pixels(_box_mask(_BRIM), _lit((_BRIM, 40), (thread, 90)), _nothing())

    assert kept == _nothing().inverted()


def test_own_pixels_leave_out_the_pieces_to_draw_again():
    part = _two_boxes(_TAIL, _ROOT)

    kept = own_pixels(part, _lit((_TAIL, 150), (_ROOT, 50)), _box_mask(_ROOT))

    assert not _white(kept, 170, 130)
    assert _white(kept, 90, 130)


def test_redrawn_draws_a_piece_in_shadow_again_and_keeps_the_rest():
    part = _two_boxes(_TAIL, _ROOT)

    lock = redrawn(part, again=_box_mask(_ROOT))

    assert _white(lock, 170, 130)
    assert _white(lock, 150, 130)
    assert not _white(lock, 90, 130)


def test_in_front_takes_every_copy_of_a_part_that_only_touches_this_one():
    belt = _box_mask((40, 100, 200, 120))
    pouch = _box_mask((60, 96, 80, 124))
    pouches = _two_boxes((60, 96, 80, 124), (150, 96, 170, 124))

    assert in_front(belt, pouch, pouches) == EVERY


def test_in_front_takes_only_the_best_copy_when_the_copies_include_this_part():
    # SAM counted a face mask as a second bandana: every "bandana" would erase the mask.
    mask = _box_mask((80, 140, 180, 200))
    bandana = _box_mask((80, 80, 180, 110))
    bandanas = _two_boxes((80, 80, 180, 110), (80, 140, 180, 200))

    assert in_front(mask, bandana, bandanas) == ONE


def test_in_front_takes_nothing_when_the_other_part_is_this_one():
    mask = _box_mask((80, 140, 180, 200))

    assert in_front(mask, mask, mask) is None


def test_in_pieces_is_a_part_with_smaller_pieces_close_to_its_best_copy():
    # An axe's head: the handle across it splits it into a big blade and a small one.
    big = _box_mask((120, 60, 200, 160))
    head = _two_boxes((120, 60, 200, 160), (80, 80, 105, 140))

    assert in_pieces(big, head)


@pytest.mark.parametrize(
    ("one", "every"),
    [
        # Only one copy.
        ((120, 60, 200, 160), None),
        # A pair: the other copy is as big.
        ((40, 100, 80, 140), (160, 100, 200, 140)),
        # A smaller copy far away: the far wheel of a car.
        ((40, 100, 80, 140), (200, 110, 230, 135)),
    ],
)
def test_in_pieces_is_not_one_copy_a_pair_or_a_far_copy(one, every):
    best = _box_mask(one)
    copies = best if every is None else _two_boxes(one, every)

    assert not in_pieces(best, copies)


def test_slits_is_the_share_of_the_part_its_narrow_cuts_would_fill():
    # The notches in the brim of a hat, in a drawing on white.
    notch = (118, 130, 120, 160)

    assert slits(_lit((_BRIM, 40), (notch, 255))) == pytest.approx(60 / (9600 - 60))


def test_slits_leaves_out_the_cuts_in_the_pixels_the_part_keeps():
    # The left notch is in the picture, the right one is the editor's.
    left, right = (60, 130, 62, 160), (158, 130, 160, 160)
    kept = read_mask(mask_bytes(128, 128, (0, 0, 50, 128)))

    share = slits(_lit((_BRIM, 40), (left, 255), (right, 255)), kept)

    assert share == pytest.approx(60 / (9600 - 120))


def test_slits_leaves_out_the_wide_openings_and_a_drawing_with_nothing_in_it():
    # The room between two boots is part of their shape.
    left, right = (40, 100, 100, 200), (130, 100, 190, 200)

    assert slits(_lit((left, 40), (right, 40))) == 0
    assert slits(_lit()) == 0
