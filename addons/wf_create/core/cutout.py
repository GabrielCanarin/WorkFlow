# What the code decides from the masks SAM gives for a part: whether it was found, the close-up to
# cut it from, which of its two outlines to trust, which of its pieces lie in shadow and where the
# editor may draw. Every number is a share of the picture, so the small copies of the masks answer
# as well as the full ones.
from collections.abc import Sequence
from dataclasses import dataclass

from .masks import Mask, darker
from .zoom import Region, square

# Under this share of the frame SAM marked a speck, not a part: a visor slit read as "hair", or
# nothing at all for a ring (real PC tests).
_FOUND_SHARE = 0.0003
# The same for the cut-out, which fills far more of its close-up.
_CUT_SHARE = 0.003
# Room around a part in its close-up, and the least a close-up shows of the frame.
_MARGIN = 1.4
_LEAST = 0.16
# The outline SAM draws on the close-up is sharper, but now and then it loses half the part or
# comes out speckled; under this agreement with the first outline, the first one is kept.
_AGREE = 0.7
# How far past the part and the gaps between its pieces the editor may draw, as a share of the
# close-up. Free to draw anywhere, it gave a fingerless glove fingers and a boot its pair behind
# it (real PC tests).
_REACH = 1 / 32
# A part that shows less than this share of the area it spans is mostly hidden, so its outline
# cannot bound it: held to it, a shield behind a knight came back as the half that showed (real
# PC test).
_SHOWN = 0.4

# Covering more than this share of a part, another part's mask is that same part, not something
# in front of it.
_SAME = 0.5
# A piece of a part apart from its biggest one, and under this share of its brightness, lies in
# the shadow of what hid the rest. Kept, the dark root of a fox's tail that showed between her
# legs came out as a dark flap; drawn again from the lit piece, the tail came out whole and of
# one color. The two halves of an axe's blade and the locks of hair beside a face kept two
# thirds of the brightness or more (real PC tests).
_SHADE = 0.5

# Darker than this on the close-up is the subject, not the white behind it.
_PAPER = 235
# What crosses a part leaves a ragged edge on it: slits a few pixels wide and stray light hairs.
# Kept, they came back as tears, loose threads and holes in a hat's brim (real PC test). The edge
# drawn again reaches this far into the part, in pixels of the small masks, and only where the
# part is thicker than twice the second number: a staff would lose all of itself.
_RAGGED = 4
_THICK = 5
# Something beside a part this many pixels thick or less is a loose thread, not what crossed it.
# Between two pixels of the part, twice as wide a strand still lies across it.
_THREAD = 4
# A gap in the outline of a drawing narrower than two of these is a cut, not an opening: a share
# of the drawing's width.
_SLIT = 1 / 192

SHARP = 0
ROUGH = 1
ONE = 0
EVERY = 1


@dataclass(frozen=True)
class Spot:
    area: int
    region: Region


def find_spot(mask: Mask, frame: int) -> Spot | None:
    # Where the mask's part is in a frame-wide picture, or None when it marks no part.
    box = mask.box
    area = mask.area
    if box is None or area < _FOUND_SHARE * mask.width * mask.height:
        return None
    scale = frame / mask.width
    left, top, right, bottom = (value * scale for value in box)
    return Spot(area, square((left, top, right, bottom), frame, _MARGIN, _LEAST))


def pick_outline(sharp: Mask, rough: Mask) -> int | None:
    # SHARP or ROUGH, or None when neither holds enough of the close-up to be a part.
    choice = SHARP if sharp.shared(rough) >= _AGREE else ROUGH
    kept = sharp if choice == SHARP else rough
    return choice if kept.area >= _CUT_SHARE * kept.width * kept.height else None


def in_front(part: Mask, one: Mask, every: Mask) -> int | None:
    # Which mask of a smaller part comes off this one: EVERY copy of it, only its best ONE when
    # its copies include this very part (SAM counted a ninja's face mask as a second bandana,
    # and taking every bandana off left no mask, real PC test), or None when even that is it.
    same = _SAME * part.area
    if part.overlap(every) <= same:
        return EVERY
    return ONE if part.overlap(one) <= same else None


def in_pieces(one: Mask, every: Mask) -> bool:
    # Whether SAM's other copies of a part are pieces of the best one that something in front
    # splits apart: smaller together than the best copy, and within half its size of it. The
    # handle across an axe's head came back as one blade of two, and the handle without its top
    # (real PC test). A pair is as big, and the far wheel of a car lies farther away.
    rest = every.minus(one)
    box, around = one.box, rest.box
    if box is None or around is None or rest.area >= one.area:
        return False
    left, top, right, bottom = box
    reach = max(right - left, bottom - top) // 2
    return (
        around[0] >= left - reach
        and around[1] >= top - reach
        and around[2] <= right + reach
        and around[3] <= bottom + reach
    )


def in_shadow(part: Mask, brightness: Sequence[bytes]) -> Mask:
    # The pieces of the part to draw again rather than keep, from how bright each pixel of its
    # cut-out is at the mask's size.
    biggest, *rest = part.pieces() or [part]
    lit = _SHADE * _brightness(biggest, brightness)
    shaded = part.minus(part)
    for piece in rest:
        if _brightness(piece, brightness) < lit:
            shaded = shaded.joined(piece)
    return shaded


def _brightness(piece: Mask, brightness: Sequence[bytes]) -> float:
    total = sum(
        values[x]
        for row, values in zip(piece.rows, brightness, strict=True)
        for x in range(row.bit_length())
        if row >> x & 1
    )
    return total / piece.area if piece.area else 0.0


def crossed(part: Mask, close_up: Sequence[bytes]) -> Mask:
    # The edge of the part along whatever lies over it or against it, from how bright each pixel
    # of its close-up is at the mask's size. The edges against the background stay out.
    others = darker(close_up, _PAPER).minus(part).shrunk(1).grown(1)
    return part.both(others.grown(_RAGGED)).both(part.shrunk(_THICK).grown(_THICK + 1))


def own_pixels(part: Mask, close_up: Sequence[bytes], again: Mask) -> Mask:
    # On where the finished picture shows the part as the picture has it, or the white beside it,
    # and off where it shows the editor's drawing: over what crossed the part, along that edge and
    # over the pieces to draw again. A mend of the whole part smoothed away the vines and tears of
    # a hat and the scratches of a helmet (real PC test).
    beside = darker(close_up, _PAPER).minus(part)
    half = _THREAD // 2
    over = beside.shrunk(half).grown(half + 1).both(beside)
    # The part's soft edge reaches a pixel past its mask.
    gaps = part.grown(_THREAD).shrunk(_THREAD).minus(part.grown(1))
    return over.joined(gaps.both(beside)).joined(again).grown(_RAGGED).inverted()


def mostly_hidden(part: Mask) -> bool:
    return part.area < _SHOWN * part.filled().area


def redrawn(part: Mask, free: bool = False, again: Mask | None = None) -> Mask:
    # On where the editor draws: the gaps between the part's pieces and a rim around it, or the
    # whole close-up when it is free to or the part is mostly hidden. The part's own pixels,
    # less a pixel around them and those to draw again, stay exactly as they are.
    kept = (part if again is None else part.minus(again)).shrunk(1)
    if free or mostly_hidden(part):
        return kept.inverted()
    return part.filled().grown(round(_REACH * part.width)).minus(kept)


def slits(drawing: Sequence[bytes], kept: Mask | None = None) -> float:
    # How much of the part its narrow cuts would fill, from how bright each pixel of a drawing on
    # white is, less the cuts in the pixels kept from the picture: the notches in a hat's brim,
    # but also the gaps between a chain's links, so it only compares drawings of the same part.
    part = darker(drawing, _PAPER)
    reach = round(_SLIT * part.width)
    cuts = part.grown(reach).shrunk(reach).minus(part)
    if kept is not None:
        cuts = cuts.minus(kept.enlarged(part.width // kept.width))
    return cuts.area / part.area if part.area else 0.0
