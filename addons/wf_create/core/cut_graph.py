# ComfyUI API graphs that find the parts in the picture and cut each one out of a close-up. SAM 3
# marks a part by its name on the framed subject, then again on a close-up of the sharper frame,
# and the part's own pixels are pasted on white: the editor completes that cut-out instead of
# drawing the part again, so it keeps the pose, shape and colors it has in the picture. A piece in
# the shadow of what hid the rest is covered in white afterwards, for the editor to draw again.
import re
from collections.abc import Sequence
from dataclasses import dataclass

from .graphs import GraphBuilder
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
# The rim redrawn around the parts taken off an object's body, in pixels of the frame.
_SHELL_RIM = 8
_WHITE = 0xFFFFFF
_NOT_A_WORD = re.compile(r"[^a-z0-9]+")

Saves = tuple[str, str, str]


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
    # Per cut, for the sharp outline and then the rough one: the cut-out, its small mask and the
    # cut-out at that small size.
    saves: tuple[tuple[Saves, Saves], ...]


def locate_graph(names: Sequence[str], prefix: str) -> LocateGraph:
    if not names:
        raise ValueError("Find at least one part.")
    builder = GraphBuilder()
    image = builder.add("LoadImage", {"image": ""})
    sam = _sam(builder)
    saves = []
    covered = None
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
        covered = every if covered is None else _both(builder, covered, every, "or")
    rim = builder.add(
        "GrowMask", {"mask": [covered, 0], "expand": _SHELL_RIM, "tapered_corners": False}
    )
    shell = _save_mask(builder, rim, f"{prefix}find_shell")
    return LocateGraph(builder.nodes, builder.normalized_weights(), image, tuple(saves), shell)


def cut_graph(cuts: Sequence[CutSpec]) -> CutGraph:
    if not cuts:
        raise ValueError("Cut out at least one part.")
    builder = GraphBuilder()
    frame = builder.add("LoadImage", {"image": ""})
    sam = _sam(builder)
    paper = builder.add(
        "EmptyImage",
        {"width": ITEM_SIZE, "height": ITEM_SIZE, "batch_size": 1, "color": _WHITE},
    )
    loads, saves = [], []
    for cut in cuts:
        cut_loads, cut_saves = _cut(builder, cut, frame, sam, paper)
        loads.append(cut_loads)
        saves.append(cut_saves)
    return CutGraph(builder.nodes, builder.normalized_weights(), frame, tuple(loads), tuple(saves))


def cover_graph(prefixes: Sequence[str]) -> ImageGraph:
    # White over what a small mask marks on each cut-out: the pieces of a part in shadow, which
    # the editor draws again. A job loads the cut-out and the mask, and saves under its prefix.
    if not prefixes:
        raise ValueError("Cover at least one cut-out.")
    builder = GraphBuilder()
    paper = builder.add(
        "EmptyImage",
        {"width": ITEM_SIZE, "height": ITEM_SIZE, "batch_size": 1, "color": _WHITE},
    )
    loads, saves = [], []
    for prefix in prefixes:
        picture = builder.add("LoadImage", {"image": ""})
        cover = builder.add("LoadImage", {"image": ""})
        scaled = _scaled(builder, cover, "nearest-exact", ITEM_SIZE)
        mask = builder.add("ImageToMask", {"image": [scaled, 0], "channel": "red"})
        pasted = builder.add(
            "ImageCompositeMasked",
            {
                "destination": [picture, 0],
                "source": [paper, 0],
                "x": 0,
                "y": 0,
                "resize_source": False,
                "mask": [mask, 0],
            },
        )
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
) -> tuple[tuple[str, ...], tuple[Saves, Saves]]:
    sharper = SHARP_SIZE // PART_SIZE
    x, y, side = cut.region
    picture = _close_up(builder, frame, (x * sharper, y * sharper, side * sharper), "lanczos")
    loads = [builder.add("LoadImage", {"image": ""}) for _ in range(1 + cut.others)]
    rough, *others = (_mask_close_up(builder, load, cut.region) for load in loads)
    taken = None
    for other in others:
        taken = other if taken is None else _both(builder, taken, other, "or")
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
        pasted = builder.add(
            "ImageCompositeMasked",
            {
                "destination": [paper, 0],
                "source": [picture, 0],
                "x": 0,
                "y": 0,
                "resize_source": False,
                "mask": [part, 0],
            },
        )
        stem = f"{cut.prefix}_{name}"
        small = _scaled(builder, pasted, "area", SMALL)
        saves.append(
            (
                builder.add("SaveImage", {"images": [pasted, 0], "filename_prefix": stem}),
                _save_mask(builder, part, f"{stem}_mask", SMALL),
                builder.add(
                    "SaveImage", {"images": [small, 0], "filename_prefix": f"{stem}_small"}
                ),
            )
        )
    return tuple(loads), (saves[0], saves[1])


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


def _save_mask(builder: GraphBuilder, mask: str, prefix: str, size: int | None = None) -> str:
    picture = builder.add("MaskToImage", {"mask": [mask, 0]})
    if size is not None:
        picture = _scaled(builder, picture, "area", size)
    return builder.add("SaveImage", {"images": [picture, 0], "filename_prefix": prefix})


def _close_up(builder: GraphBuilder, image: str, region: Region, method: str) -> str:
    x, y, side = region
    crop = builder.add(
        "ImageCrop", {"image": [image, 0], "width": side, "height": side, "x": x, "y": y}
    )
    return _scaled(builder, crop, method, ITEM_SIZE)


def _mask_close_up(builder: GraphBuilder, load: str, region: Region) -> str:
    picture = _close_up(builder, load, region, "bilinear")
    mask = builder.add("ImageToMask", {"image": [picture, 0], "channel": "red"})
    return builder.add("ThresholdMask", {"mask": [mask, 0], "value": 0.5})


def _scaled(builder: GraphBuilder, image: str, method: str, size: int) -> str:
    return builder.add(
        "ImageScale",
        {
            "image": [image, 0],
            "upscale_method": method,
            "width": size,
            "height": size,
            "crop": "disabled",
        },
    )
