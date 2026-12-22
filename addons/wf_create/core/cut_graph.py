# ComfyUI API graphs that find the parts in the picture and cut each one out of a close-up. SAM 3
# marks a part by its name on the framed subject, then again on a close-up of the sharper frame,
# and the part's own pixels are pasted on white: the editor completes that cut-out instead of
# drawing the part again, so it keeps the pose, shape and colors it has in the picture. A piece in
# the shadow of what hid the rest is covered in white afterwards, for the editor to draw again.
import re
from collections.abc import Sequence
from dataclasses import dataclass

from .graphs import GraphBuilder, close_up, paste, scaled
from .parts_graph import ITEM_SIZE, PART_SIZE, SHARP_SIZE, ImageGraph
from .zoom import Region

_SAM = "sam3.1_multiplex_fp16.safetensors"
# The side of the masks the code reads itself, small enough for plain Python.
SMALL = 256
_FOUND = 0.4
# On a close-up SAM calls cloth and background skin; this sure, it marked skin only where a
# hand or a face really showed (real PC tests).
_SKIN = 0.8
# ":N" after a name is SAM's own way to ask for up to N of them; a bare name gives the best one.
_COPIES = 8
# How far the sharp outline may leave the rough one, and the size of the specks dropped from an
# outline, in pixels of the close-up: a glove's outline came with crumbs of the sleeve beside it.
_NEAR = 12
_SPECK = 3
# How far the soft edge of a part reaches past its outline, in pixels of the close-up.
_SOFT_EDGE = 3
# The rim redrawn around the parts taken off an object's body, in pixels of the frame.
_SHELL_RIM = 8
_WHITE = 0xFFFFFF
_NOT_A_WORD = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class OutlineSaves:
    # The save nodes of a part cut along one outline: the cut-out, its small mask, the cut-out at
    # that small size and the part with the soft edge of its outline, for the finished picture.
    picture: str
    mask: str
    small: str
    own: str


@dataclass(frozen=True)
class LocateGraph:
    nodes: dict[str, dict]
    weights: dict[str, tuple[float, str]]
    image_node: str
    # Per name: its best copy and all of its copies, then both again, small.
    saves: tuple[tuple[str, str, str, str], ...]
    # White over every copy of every name, with a rim: what an object's body is drawn without.
    shell: str


@dataclass(frozen=True)
class CutSpec:
    name: str
    # (x, y, side) of the close-up in the framed subject.
    region: Region
    # How many masks of other parts follow the part's own, to be taken off it.
    others: int
    prefix: str
    # The part is in pieces, so SAM marks every copy of it on the close-up, not the best one.
    every: bool = False


@dataclass(frozen=True)
class CutGraph:
    nodes: dict[str, dict]
    weights: dict[str, tuple[float, str]]
    frame_node: str
    # Per cut: its own mask, then the other parts' masks.
    loads: tuple[tuple[str, ...], ...]
    # Per cut: along the sharp outline, then along the rough one.
    saves: tuple[tuple[OutlineSaves, OutlineSaves], ...]
    # Per cut: the close-up it was cut from, at that small size too.
    close_ups: tuple[str, ...]


def locate_graph(names: Sequence[str], prefix: str) -> LocateGraph:
    if not names:
        raise ValueError("Find at least one part.")
    builder = GraphBuilder()
    image = builder.add("LoadImage", {"image": ""})
    sam = _sam(builder)
    saves, covered = [], []
    for index, name in enumerate(names):
        text = _plain(name)
        one = _detect(builder, sam, [image, 0], text, _FOUND, "Finding the parts")
        every = _detect(builder, sam, [image, 0], f"{text}:{_COPIES}", _FOUND, "Finding the parts")
        stem = f"{prefix}find_{index}"
        saves.append(
            (
                _save_mask(builder, one, f"{stem}_one"),
                _save_mask(builder, every, f"{stem}_all"),
                _save_mask(builder, one, f"{stem}_one_small", SMALL),
                _save_mask(builder, every, f"{stem}_all_small", SMALL),
            )
        )
        covered.append(every)
    rim = builder.add(
        "GrowMask",
        {"mask": [_union(builder, covered), 0], "expand": _SHELL_RIM, "tapered_corners": False},
    )
    shell = _save_mask(builder, rim, f"{prefix}find_shell")
    return LocateGraph(builder.nodes, builder.normalized_weights(), image, tuple(saves), shell)


def cut_graph(cuts: Sequence[CutSpec]) -> CutGraph:
    if not cuts:
        raise ValueError("Cut out at least one part.")
    builder = GraphBuilder()
    frame = builder.add("LoadImage", {"image": ""})
    sam = _sam(builder)
    paper = _paper(builder)
    loads, saves, close_ups = [], [], []
    for cut in cuts:
        cut_loads, cut_saves, cut_close_up = _cut(builder, cut, frame, sam, paper)
        loads.append(cut_loads)
        saves.append(cut_saves)
        close_ups.append(cut_close_up)
    weights = builder.normalized_weights()
    return CutGraph(builder.nodes, weights, frame, tuple(loads), tuple(saves), tuple(close_ups))


def cover_graph(prefixes: Sequence[str]) -> ImageGraph:
    # White over what a small mask marks on each cut-out: the pieces of a part in shadow, which
    # the editor draws again. A job loads the cut-out and the mask, and saves under its prefix.
    if not prefixes:
        raise ValueError("Cover at least one cut-out.")
    builder = GraphBuilder()
    paper = _paper(builder)
    loads, saves = [], []
    for prefix in prefixes:
        picture = builder.add("LoadImage", {"image": ""})
        cover = builder.add("LoadImage", {"image": ""})
        sized = scaled(builder, [cover, 0], "nearest-exact", ITEM_SIZE)
        mask = builder.add("ImageToMask", {"image": [sized, 0], "channel": "red"})
        pasted = paste(builder, picture, paper, mask)
        loads.append((picture, cover))
        saves.append(
            builder.add(
                "SaveImage",
                {"images": [pasted, 0], "filename_prefix": prefix},
                1,
                "Cutting out the parts",
            )
        )
    return ImageGraph(builder.nodes, builder.normalized_weights(), tuple(loads), tuple(saves))


def _cut(
    builder: GraphBuilder, cut: CutSpec, frame: str, sam: str, paper: str
) -> tuple[tuple[str, ...], tuple[OutlineSaves, OutlineSaves], str]:
    picture = close_up(builder, [frame, 0], sharp_region(cut.region), "lanczos", ITEM_SIZE)
    loads = [builder.add("LoadImage", {"image": ""}) for _ in range(1 + cut.others)]
    rough, *others = (_mask_close_up(builder, load, cut.region) for load in loads)
    taken = _union(builder, others) if others else None
    text = f"{_plain(cut.name)}:{_COPIES}" if cut.every else _plain(cut.name)
    found = _detect(builder, sam, [picture, 0], text, _FOUND, "Cutting out the parts")
    skin = _detect(builder, sam, [picture, 0], "skin", _SKIN, "Cutting out the parts")
    near = builder.add("GrowMask", {"mask": [rough, 0], "expand": _NEAR, "tapered_corners": False})
    sharp = _both(builder, found, near, "and")
    saves = []
    for name, outline in (("sharp", sharp), ("rough", rough)):
        part = outline if taken is None else _both(builder, outline, taken, "subtract")
        part = _both(builder, part, skin, "subtract")
        for expand in (-_SPECK, _SPECK):
            part = builder.add(
                "GrowMask", {"mask": [part, 0], "expand": expand, "tapered_corners": False}
            )
        pasted = paste(builder, paper, picture, part)
        edge = builder.add(
            "GrowMask", {"mask": [part, 0], "expand": _SOFT_EDGE, "tapered_corners": False}
        )
        own = paste(builder, paper, picture, edge)
        stem = f"{cut.prefix}_{name}"
        saves.append(
            OutlineSaves(
                builder.add("SaveImage", {"images": [pasted, 0], "filename_prefix": stem}),
                _save_mask(builder, part, f"{stem}_mask", SMALL),
                _save_small(builder, pasted, f"{stem}_small"),
                builder.add("SaveImage", {"images": [own, 0], "filename_prefix": f"{stem}_own"}),
            )
        )
    close = _save_small(builder, picture, f"{cut.prefix}_close_up")
    return tuple(loads), (saves[0], saves[1]), close


def _sam(builder: GraphBuilder) -> str:
    return builder.add("CheckpointLoaderSimple", {"ckpt_name": _SAM}, 1, "Loading the AI")


def _plain(name: str) -> str:
    # Commas, colons and brackets mean something to SAM's text reader, so only words go in.
    return _NOT_A_WORD.sub(" ", name.lower()).strip()


def _detect(  # noqa: PLR0913, PLR0917 - one detection: model, picture, words, sureness, bar text
    builder: GraphBuilder, sam: str, image: list, text: str, threshold: float, message: str
) -> str:
    words = builder.add("CLIPTextEncode", {"text": text, "clip": [sam, 1]})
    return builder.add(
        "SAM3_Detect",
        {
            "model": [sam, 0],
            "image": image,
            "conditioning": [words, 0],
            "threshold": threshold,
            "refine_iterations": 2,
            "individual_masks": False,
        },
        1,
        message,
    )


def _both(builder: GraphBuilder, mask: str, other: str, operation: str) -> str:
    return builder.add(
        "MaskComposite",
        {
            "destination": [mask, 0],
            "source": [other, 0],
            "x": 0,
            "y": 0,
            "operation": operation,
        },
    )


def _union(builder: GraphBuilder, masks: Sequence[str]) -> str:
    union = masks[0]
    for mask in masks[1:]:
        union = _both(builder, union, mask, "or")
    return union


def _paper(builder: GraphBuilder) -> str:
    return builder.add(
        "EmptyImage", {"width": ITEM_SIZE, "height": ITEM_SIZE, "batch_size": 1, "color": _WHITE}
    )


def _save_mask(builder: GraphBuilder, mask: str, prefix: str, size: int | None = None) -> str:
    picture = builder.add("MaskToImage", {"mask": [mask, 0]})
    if size is not None:
        picture = scaled(builder, [picture, 0], "area", size)
    return builder.add("SaveImage", {"images": [picture, 0], "filename_prefix": prefix})


def _save_small(builder: GraphBuilder, picture: str, prefix: str) -> str:
    small = scaled(builder, [picture, 0], "area", SMALL)
    return builder.add("SaveImage", {"images": [small, 0], "filename_prefix": prefix})


def sharp_region(region: Region) -> Region:
    # The same square on the sharper copy of the frame.
    sharper = SHARP_SIZE // PART_SIZE
    x, y, side = region
    return x * sharper, y * sharper, side * sharper


def _mask_close_up(builder: GraphBuilder, load: str, region: Region) -> str:
    picture = close_up(builder, [load, 0], region, "bilinear", ITEM_SIZE)
    mask = builder.add("ImageToMask", {"image": [picture, 0], "channel": "red"})
    return builder.add("ThresholdMask", {"mask": [mask, 0], "value": 0.5})
