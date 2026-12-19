import pytest
from png_files import mask_bytes

from wf_create.core.cutout import Spot, find_spot, pick_outline, redrawn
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


def test_redrawn_is_everywhere_but_the_part_when_the_editor_is_free():
    lock = redrawn(_box_mask((40, 100, 200, 140)), free=True)

    assert _white(lock, 120, 20)
    assert not _white(lock, 120, 120)
