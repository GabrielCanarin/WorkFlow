# ComfyUI API graphs of the Parts card, small on purpose: the loop runs many of them in a row. One
# frames the subject on white, one asks the vision model a batch of questions, one has Qwen Image
# Edit draw, and one frames the finished parts for the cards. The suggestion has its own graph.
import re
from dataclasses import dataclass

from .graphs import JUDGE_MODEL, GraphBuilder
from .part_prompts import SUGGEST_PROMPT, Subject

MAX_VARIATIONS = 8
PART_SIZE = 1024
CHECK_SIZE = 960
_UNET = "qwen_image_edit_2511_int8_convrot.safetensors"
_LIGHTNING = "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"
_TEXT_ENCODER = "qwen_2.5_vl_7b_fp8_scaled.safetensors"
_VAE = "qwen_image_vae.safetensors"
_BACKGROUND_MODEL = "birefnet.safetensors"
_STEPS = 4
_SHIFT = 3.1
# A little room around the subject, so the editor sees its whole outline.
_SUBJECT_PAD = 1.12
_PART_PAD = 1.1
_CHECK_PAD = 1.04
_PAIR_SIZE = 640
_NOT_SLUG = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class PartsRequest:
    parts: tuple[str, ...]
    variations: int
    seed: int
    prefix: str
    # Every part on the card, so each part's prompt can name the others to leave out.
    known: tuple[str, ...] = ()
    # Found by Suggest Parts; without it the vision model says what the image shows.
    subject: Subject | None = None

    def __post_init__(self) -> None:
        if not self.parts:
            raise ValueError("Pick at least one part to generate.")
        if any(not part.strip() for part in self.parts):
            raise ValueError("Every part needs a name.")
        if not 1 <= self.variations <= MAX_VARIATIONS:
            raise ValueError(f"Variations must be 1 to {MAX_VARIATIONS}, got {self.variations}.")


@dataclass(frozen=True)
class Question:
    text: str
    # (x, y, width, height) of a close-up of the framed drawing, or None for the whole picture.
    region: tuple[int, int, int, int] | None = None
    # Beside the subject's picture, for questions that compare the two.
    paired: bool = False
    # Room for the answer: a yes or no needs a few tokens, a list of items many more.
    tokens: int = 8


@dataclass(frozen=True)
class ImageGraph:
    nodes: dict[str, dict]
    weights: dict[str, tuple[float, str]]
    loads: tuple[str, ...]
    saves: tuple[str, ...]


@dataclass(frozen=True)
class AskGraph:
    nodes: dict[str, dict]
    weights: dict[str, tuple[float, str]]
    image_node: str
    reference_node: str | None
    answer_nodes: tuple[str, ...]


@dataclass(frozen=True)
class SuggestGraph:
    nodes: dict[str, dict]
    weights: dict[str, tuple[float, str]]
    text_node: str


def part_slug(name: str) -> str:
    # File names of a part's images, so the meshes made from them are named after the part.
    return _NOT_SLUG.sub("_", name.lower()).strip("_") or "part"


def suggest_graph() -> SuggestGraph:
    builder = GraphBuilder()
    # The engine names the uploaded image; the run fills it in before queueing the graph.
    image = builder.add("LoadImage", {"image": ""})
    scaled = builder.add(
        "ImageScaleToTotalPixels",
        {"image": [image, 0], "upscale_method": "area", "megapixels": 1.0, "resolution_steps": 1},
    )
    model = _vision_model(builder)
    answer = builder.add(
        "TextGenerate",
        {
            "clip": [model, 0],
            "prompt": SUGGEST_PROMPT,
            "max_length": 128,
            "sampling_mode": "off",
            "image": [scaled, 0],
        },
        3,
        "Looking for parts",
    )
    text = builder.add("PreviewAny", {"source": [answer, 0]})
    return SuggestGraph(builder.nodes, builder.normalized_weights(), text)


def frame_graph(prefix: str) -> ImageGraph:
    # The subject cut out and framed on white: every drawing and question starts from it.
    builder = GraphBuilder()
    image = builder.add("LoadImage", {"image": ""})
    remover = _remover(builder)
    framed = _cut_out(builder, [image, 0], remover, PART_SIZE, _SUBJECT_PAD)
    save = builder.add(
        "SaveImage", {"images": [framed, 0], "filename_prefix": f"{prefix}source"}, 1, "Framing"
    )
    return ImageGraph(builder.nodes, builder.normalized_weights(), (image,), (save,))


def edit_graph(  # noqa: PLR0913 - one Qwen edit: prompt, batch, seed, files and the second image
    prompt: str, count: int, seed: int, prefix: str, label: str, *, second: bool = False
) -> ImageGraph:
    builder = GraphBuilder()
    image = builder.add("LoadImage", {"image": ""})
    unet = builder.add(
        "UNETLoader", {"unet_name": _UNET, "weight_dtype": "default"}, 2, "Loading the AI"
    )
    fast = builder.add(
        "LoraLoaderModelOnly",
        {"model": [unet, 0], "lora_name": _LIGHTNING, "strength_model": 1.0},
    )
    shifted = builder.add("ModelSamplingAuraFlow", {"model": [fast, 0], "shift": _SHIFT})
    model = builder.add("CFGNorm", {"model": [shifted, 0], "strength": 1.0})
    encoder = builder.add(
        "CLIPLoader", {"clip_name": _TEXT_ENCODER, "type": "qwen_image"}, 1, "Loading the AI"
    )
    vae = builder.add("VAELoader", {"vae_name": _VAE})
    images = {"image1": [image, 0]}
    loads = [image]
    if second:
        # Without the VAE the second image only guides the text; the first stays the only latent
        # reference, so a mannequin shapes the body without being copied into it.
        extra = builder.add("LoadImage", {"image": ""})
        images["image2"] = [extra, 0]
        loads.append(extra)
    reference = builder.add("VAEEncode", {"pixels": [image, 0], "vae": [vae, 0]})
    text = builder.add(
        "TextEncodeQwenImageEditPlus", {"clip": [encoder, 0], "prompt": prompt} | images
    )
    referenced = builder.add(
        "ReferenceLatent", {"conditioning": [text, 0], "latent": [reference, 0]}
    )
    positive = builder.add(
        "FluxKontextMultiReferenceLatentMethod",
        {"conditioning": [referenced, 0], "reference_latents_method": "index_timestep_zero"},
    )
    negative = builder.add("ConditioningZeroOut", {"conditioning": [text, 0]})
    latent = builder.add(
        "EmptySD3LatentImage", {"width": PART_SIZE, "height": PART_SIZE, "batch_size": count}
    )
    sampled = builder.add(
        "KSampler",
        {
            "model": [model, 0],
            "positive": [positive, 0],
            "negative": [negative, 0],
            "latent_image": [latent, 0],
            "seed": seed,
            "steps": _STEPS,
            "cfg": 1.0,
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": 1.0,
        },
        2 + 2 * count,
        label,
    )
    decoded = builder.add("VAEDecode", {"samples": [sampled, 0], "vae": [vae, 0]})
    save = builder.add("SaveImage", {"images": [decoded, 0], "filename_prefix": prefix})
    return ImageGraph(builder.nodes, builder.normalized_weights(), tuple(loads), (save,))


def ask_graph(questions: tuple[Question, ...], *, framed: bool) -> AskGraph:
    # Every question about one picture in one graph, so the vision model loads once.
    if not questions:
        raise ValueError("Ask at least one question.")
    builder = GraphBuilder()
    image = builder.add("LoadImage", {"image": ""})
    picture = [image, 0]
    if framed:
        remover = _remover(builder)
        picture = [_cut_out(builder, picture, remover, CHECK_SIZE, _CHECK_PAD), 0]
    model = _vision_model(builder)
    reference = None
    pair = None
    if any(question.paired for question in questions):
        reference = builder.add("LoadImage", {"image": ""})
        pair = [_side_by_side(builder, [reference, 0], picture), 0]
    answers = []
    for question in questions:
        source = pair if question.paired else picture
        if question.region is not None:
            x, y, width, height = question.region
            crop = builder.add(
                "ImageCrop", {"image": picture, "width": width, "height": height, "x": x, "y": y}
            )
            source = [crop, 0]
        answer = builder.add(
            "TextGenerate",
            {
                "clip": [model, 0],
                "prompt": question.text,
                "max_length": question.tokens,
                "sampling_mode": "off",
                "image": source,
            },
            1,
            "Checking",
        )
        answers.append(builder.add("PreviewAny", {"source": [answer, 0]}))
    return AskGraph(builder.nodes, builder.normalized_weights(), image, reference, tuple(answers))


def finish_graph(count: int, prefix: str) -> ImageGraph:
    # Each finished drawing framed on its own, saved under the part's name for the Part card.
    builder = GraphBuilder()
    remover = _remover(builder)
    loads, saves = [], []
    for _ in range(count):
        image = builder.add("LoadImage", {"image": ""})
        framed = _cut_out(builder, [image, 0], remover, PART_SIZE, _PART_PAD)
        loads.append(image)
        saves.append(
            builder.add(
                "SaveImage", {"images": [framed, 0], "filename_prefix": prefix}, 1, "Framing"
            )
        )
    return ImageGraph(builder.nodes, builder.normalized_weights(), tuple(loads), tuple(saves))


def _vision_model(builder: GraphBuilder) -> str:
    return builder.add(
        "CLIPLoader",
        {"clip_name": JUDGE_MODEL, "type": "stable_diffusion"},
        2,
        "Loading the AI",
    )


def _remover(builder: GraphBuilder) -> str:
    return builder.add("LoadBackgroundRemovalModel", {"bg_removal_name": _BACKGROUND_MODEL})


def _cut_out(builder: GraphBuilder, image: list, remover: str, size: int, pad: float) -> str:
    mask = builder.add("RemoveBackground", {"bg_removal_model": [remover, 0], "image": image})
    return builder.add(
        "ImageCropToMask",
        {
            "images": image,
            "masks": [mask, 0],
            "width": size,
            "height": size,
            "pad_factor": pad,
            "grow_mask": 0,
            "background": "#ffffff",
        },
    )


def _side_by_side(builder: GraphBuilder, left: list, right: list) -> str:
    scaled = [
        builder.add(
            "ImageScale",
            {
                "image": image,
                "upscale_method": "area",
                "width": _PAIR_SIZE,
                "height": _PAIR_SIZE,
                "crop": "disabled",
            },
        )
        for image in (left, right)
    ]
    return builder.add(
        "ImageStitch",
        {
            "image1": [scaled[0], 0],
            "image2": [scaled[1], 0],
            "direction": "right",
            "match_image_size": True,
            "spacing_width": 16,
            "spacing_color": "white",
        },
    )
