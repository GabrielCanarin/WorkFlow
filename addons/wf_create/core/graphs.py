# ComfyUI API graph for image to mesh (Pixal3D + TRELLIS.2 shape), and its check against the
# engine's /object_info, so a node, input or value the engine lacks fails in tests.
from dataclasses import dataclass

from .profiles import Profile
from .sides import View, ordered

CROP_SIZE = 1024
UPSAMPLE_ABOVE = 512
LONG_UPSAMPLE_ABOVE = 1024
# Refined meshes, and the clean mesh kept in their place, stop here: enough detail to paint.
REFINED_FACE_CAP = 1_000_000
_RESOLUTIONS = {Profile.LIGHT: 512, Profile.STANDARD: 1024, Profile.STRONG: 1536}
# Standard cleans on the grid its shape was sculpted on, as a coarser one only loses detail: a
# dress cleaned at 768 looked melted (real PC run). Strong stops at 1024, the finest grid a clean
# has run at on a real PC.
_CLEAN_GRID = {Profile.LIGHT: 512, Profile.STANDARD: 1024, Profile.STRONG: 1024}
_STRUCTURE_SEED_OFFSET = 14
# Smoothing passes after the last clean: 2 clear the voxel steps, while 20 (the maximum) left a
# refined dress like putty, its lacing and seams gone (real PC tests).
_SMOOTHING = 2
# The template's schedule: 8 / 12 / 8 saved only a few seconds and left thin cloth full of holes
# once refined (real PC tests).
_STRUCTURE_STEPS = 12
_SHAPE_STEPS = 20
_UPSAMPLE_STEPS = 12
# Seeds stay below the signed 32-bit range once the structure offset is added.
SEED_LIMIT = 2**31 - _STRUCTURE_SEED_OFFSET
_SAMPLER = {"cfg": 7.5, "sampler_name": "euler", "denoise": 1.0}
VISION_MODEL = "qwen3vl_4b_fp8_scaled.safetensors"
BACKGROUND_MODEL = "birefnet.safetensors"
_LITERAL_TYPES: dict[str, tuple[type, ...]] = {
    "INT": (int,),
    "FLOAT": (int, float),
    "BOOLEAN": (bool,),
    "STRING": (str,),
    "COLOR": (str,),
    "LOAD_3D": (dict,),
}

type Link = list[str | int]


@dataclass(frozen=True)
class MeshRequest:
    remove_background: bool
    final_faces: int
    seed: int
    prefix: str
    profile: Profile
    refine: bool = False
    # The sides of the object the images show, in walking order; the first is the pose.
    views: tuple[View, ...] = ()

    def __post_init__(self) -> None:
        if self.final_faces <= 0:
            raise ValueError(f"Final faces must be positive, got {self.final_faces}.")
        if self.views != ordered(self.views) or len(set(self.views)) != len(self.views):
            raise ValueError(f"Views must be distinct and in walking order, got {self.views}.")


@dataclass(frozen=True)
class Graph:
    nodes: dict[str, dict]
    weights: dict[str, tuple[float, str]]
    mesh_node: str
    crop_node: str
    # The LoadImage nodes, one per view in the request's order (one for a single image).
    loads: tuple[str, ...]


class GraphBuilder:
    def __init__(self) -> None:
        self.nodes: dict[str, dict] = {}
        self.weights: dict[str, tuple[float, str]] = {}

    def add(self, class_type: str, inputs: dict, weight: float = 0.0, message: str = "") -> str:
        node_id = str(len(self.nodes) + 1)
        self.nodes[node_id] = {"class_type": class_type, "inputs": inputs}
        if weight:
            self.weights[node_id] = (weight, message)
        return node_id

    def normalized_weights(self) -> dict[str, tuple[float, str]]:
        total = sum(weight for weight, _ in self.weights.values())
        return {key: (weight / total, message) for key, (weight, message) in self.weights.items()}


def image_to_mesh(request: MeshRequest) -> Graph:
    builder = GraphBuilder()
    if len(request.views) > 1:
        loads, crops = _framed_views(builder, request.views)
        crop = crops[request.views[0].pixal_input]
    else:
        # The engine names the uploaded image; the run fills it in before queueing the graph.
        image = builder.add("LoadImage", {"image": ""})
        loads, crops = (image,), None
        mask = subject_mask(builder, image, request.remove_background)
        crop = _crop(builder, [image, 0], mask)
    crop_save = builder.add(
        "SaveImage", {"images": [crop, 0], "filename_prefix": f"{request.prefix}crop"}
    )
    latent, shape_vae = _shape_latent(builder, crop, crops, request)
    mesh = builder.add(
        "VaeDecodeShapeTrellis", {"samples": latent, "vae": shape_vae}, 4, "Building the mesh"
    )
    # Twice, as the published Hi3D workflows do against stair steps and broken thin parts.
    grid = _CLEAN_GRID[request.profile]
    closed = close_mesh(builder, [mesh, 0], grid, smoothing=0)
    clean = close_mesh(builder, [closed, 0], grid)
    # Hi3D reads the mesh on a 64-cell grid, so the cap costs the refine nothing, and the same
    # mesh is light enough to paint when refining fails.
    faces = REFINED_FACE_CAP if request.refine else request.final_faces
    simple = decimate_mesh(builder, [clean, 0], faces)
    glb = save_mesh(builder, [simple, 0], request.prefix)
    return Graph(builder.nodes, builder.normalized_weights(), glb, crop_save, loads)


def _crop(builder: GraphBuilder, image: Link, mask: Link) -> str:
    return builder.add(
        "ImageCropToMask",
        {
            "images": image,
            "masks": mask,
            "width": CROP_SIZE,
            "height": CROP_SIZE,
            "pad_factor": 1.1,
            "grow_mask": 0,
            "background": "#000000",
        },
    )


def scaled(builder: GraphBuilder, image: Link, method: str, size: int) -> str:
    return builder.add(
        "ImageScale",
        {
            "image": image,
            "upscale_method": method,
            "width": size,
            "height": size,
            "crop": "disabled",
        },
    )


def close_up(
    builder: GraphBuilder, image: Link, region: tuple[int, int, int], method: str, size: int
) -> str:
    # The square at x, y with the given side, brought to size on both sides.
    x, y, side = region
    crop = builder.add("ImageCrop", {"image": image, "width": side, "height": side, "x": x, "y": y})
    return scaled(builder, [crop, 0], method, size)


def paste(builder: GraphBuilder, destination: str, source: str, mask: str) -> str:
    # The source over the destination where the mask is white, once per image of the destination.
    return builder.add(
        "ImageCompositeMasked",
        {
            "destination": [destination, 0],
            "source": [source, 0],
            "x": 0,
            "y": 0,
            "resize_source": False,
            "mask": [mask, 0],
        },
    )


def scaled_to_megapixel(builder: GraphBuilder, image: Link) -> str:
    return builder.add(
        "ImageScaleToTotalPixels",
        {"image": image, "upscale_method": "lanczos", "megapixels": 1.0, "resolution_steps": 1},
    )


def _framed_views(
    builder: GraphBuilder, views: tuple[View, ...]
) -> tuple[tuple[str, ...], dict[str, str]]:
    # Every view cut out on black and framed by one box around all of them, so the object keeps
    # one scale across the views as Pixal3D expects. Returns the loads and the crop per side.
    remover = background_remover(builder, 1, "Removing the background")
    loads, cutouts, union = [], [], None
    for _ in views:
        image = builder.add("LoadImage", {"image": ""})
        scaled = scaled_to_megapixel(builder, [image, 0])
        mask = builder.add(
            "RemoveBackground",
            {"bg_removal_model": [remover, 0], "image": [scaled, 0]},
            1,
            "Removing the background",
        )
        alpha = builder.add("MaskToImage", {"mask": [mask, 0]})
        black = builder.add(
            "ImageBlend",
            {
                "image1": [scaled, 0],
                "image2": [alpha, 0],
                "blend_factor": 1.0,
                "blend_mode": "multiply",
            },
        )
        loads.append(image)
        cutouts.append(black)
        union = (
            mask
            if union is None
            else builder.add(
                "MaskComposite",
                {
                    "destination": [union, 0],
                    "source": [mask, 0],
                    "x": 0,
                    "y": 0,
                    "operation": "add",
                },
            )
        )
    crops = {
        view.pixal_input: _crop(builder, [cutout, 0], [union, 0])
        for view, cutout in zip(views, cutouts, strict=True)
    }
    return tuple(loads), crops


def close_mesh(
    builder: GraphBuilder, mesh: Link, resolution: int, smoothing: int = _SMOOTHING
) -> str:
    # One watertight solid: double shells go and small holes and cracks close (AZE's clean step).
    return builder.add(
        "RemeshMesh",
        {
            "mesh": mesh,
            "resolution": resolution,
            "sign_mode": "solid",
            "sign_mode.fill": 20.0,
            "sign_mode.qef": False,
            "band": 1.0,
            "project_back": 0.0,
            "fix_poles": False,
            "smooth_iters": smoothing,
            "drop_small_components": 0.01,
            "precluster_max_verts": 20_000_000,
        },
        6,
        "Cleaning the mesh",
    )


def save_mesh(builder: GraphBuilder, mesh: Link, prefix: str, name: str = "mesh") -> str:
    return builder.add(
        "SaveGLB", {"mesh": mesh, "filename_prefix": f"{prefix}{name}"}, 1, "Saving the mesh"
    )


def vision_model(builder: GraphBuilder, message: str) -> str:
    return builder.add(
        "CLIPLoader", {"clip_name": VISION_MODEL, "type": "stable_diffusion"}, 2, message
    )


def ask_text(  # noqa: PLR0913, PLR0917 - one TextGenerate call and its progress share
    builder: GraphBuilder,
    model: str,
    prompt: str,
    image: Link,
    tokens: int,
    weight: float,
    message: str,
) -> str:
    # The vision model's greedy answer about one image, read back through a PreviewAny node.
    answer = builder.add(
        "TextGenerate",
        {
            "clip": [model, 0],
            "prompt": prompt,
            "max_length": tokens,
            "sampling_mode": "off",
            "image": image,
        },
        weight,
        message,
    )
    return builder.add("PreviewAny", {"source": [answer, 0]})


def background_remover(builder: GraphBuilder, weight: float = 0.0, message: str = "") -> str:
    return builder.add(
        "LoadBackgroundRemovalModel", {"bg_removal_name": BACKGROUND_MODEL}, weight, message
    )


def decimate_mesh(builder: GraphBuilder, mesh: Link, faces: int) -> str:
    return builder.add(
        "DecimateMesh",
        {"mesh": mesh, "target_face_count": faces, "placement_mode": "midpoint"},
        2,
        "Simplifying the mesh",
    )


def subject_mask(builder: GraphBuilder, image: str, remove_background: bool) -> Link:
    if not remove_background:
        # LoadImage gives 1 - alpha, so the subject is 0 until it is inverted.
        return [builder.add("InvertMask", {"mask": [image, 1]}), 0]
    model = background_remover(builder, 1, "Removing the background")
    remover = builder.add(
        "RemoveBackground",
        {"bg_removal_model": [model, 0], "image": [image, 0]},
        1,
        "Removing the background",
    )
    return [remover, 0]


def _shape_latent(
    builder: GraphBuilder, crop: str, crops: dict[str, str] | None, request: MeshRequest
) -> tuple[Link, Link]:
    # The shape latent at the profile's resolution and the VAE that decodes it.
    unet = builder.add(
        "UNETLoader",
        {"unet_name": "pixal3d_bf16.safetensors", "weight_dtype": "default"},
        6,
        "Loading the AI",
    )
    dino = builder.add(
        "CLIPVisionLoader",
        {"clip_name": "dino_v3_L_naf_fp32.safetensors"},
        1,
        "Loading the AI",
    )
    vae = builder.add("VAELoader", {"vae_name": "trellis_2_shape_vae_bf16.safetensors"})
    conditioning = _conditioning(builder, crop, crops, dino)
    positive, negative = [conditioning, 0], [conditioning, 1]
    structure_model, shape_model = _guided_models(builder, unet)

    empty = builder.add("EmptyTrellis2LatentStructure", {"batch_size": 1})
    structure_sampler = builder.add(
        "KSampler",
        sampler(
            structure_model,
            request.seed + _STRUCTURE_SEED_OFFSET,
            _STRUCTURE_STEPS,
            "normal",
            (positive, negative, [empty, 0]),
        ),
        6,
        "Building the volume",
    )
    structure = builder.add(
        "VaeDecodeStructureTrellis2",
        {"samples": [structure_sampler, 0], "vae": [vae, 0], "resolution": "32"},
        1,
        "Building the volume",
    )
    shape_stage = builder.add(
        "Trellis2ShapeStage",
        {"positive": positive, "negative": negative, "voxel": [structure, 0]},
    )
    shape_sampler = builder.add(
        "KSampler",
        sampler(shape_model, request.seed, _SHAPE_STEPS, "normal", stage_outputs(shape_stage)),
        12,
        "Sculpting the shape",
    )
    resolution = _RESOLUTIONS[request.profile]
    if resolution <= UPSAMPLE_ABOVE:
        return [shape_sampler, 0], [vae, 0]

    upsample = builder.add(
        "Trellis2UpsampleStage",
        {
            "positive": [shape_stage, 0],
            "negative": [shape_stage, 1],
            "shape_latent": [shape_sampler, 0],
            "vae": [vae, 0],
            "target_resolution": resolution,
        },
    )
    upsample_sampler = builder.add(
        "KSampler",
        sampler(shape_model, request.seed, _UPSAMPLE_STEPS, "simple", stage_outputs(upsample)),
        16 if resolution > LONG_UPSAMPLE_ABOVE else 10,
        "Refining the shape",
    )
    return [upsample_sampler, 0], [vae, 0]


def _conditioning(builder: GraphBuilder, crop: str, crops: dict[str, str] | None, dino: str) -> str:
    # The camera is measured on the pose view; generated views copy its camera.
    moge = builder.add(
        "LoadMoGeModel",
        {"model_name": "moge_2_vitl_normal_fp16.safetensors"},
        1,
        "Measuring the camera",
    )
    geometry = builder.add(
        "MoGeInference",
        {
            "moge_model": [moge, 0],
            "image": [crop, 0],
            "resolution_level": 9,
            "fov_x_degrees": 0.0,
            "batch_size": 4,
            "force_projection": True,
            "apply_mask": True,
            "refine_steps": 3,
        },
        2,
        "Measuring the camera",
    )
    fov = builder.add(
        "MoGeGeometryToFOV",
        {"moge_geometry": [geometry, 0], "axis": "horizontal", "unit": "degrees"},
    )
    if crops is not None:
        return builder.add(
            "Pixal3DMultiViewConditioning",
            {"clip_vision_model": [dino, 0], "fov": [fov, 0]}
            | {side: [node, 0] for side, node in crops.items()},
            1,
            "Reading the views",
        )
    return builder.add(
        "Pixal3DConditioning",
        {"clip_vision_model": [dino, 0], "image": [crop, 0], "camera_angle_x": [fov, 0]},
        1,
        "Reading the image",
    )


def _guided_models(builder: GraphBuilder, unet: str) -> tuple[Link, Link]:
    structure_cfg = builder.add(
        "CFGOverride",
        {"model": [unet, 0], "cfg": 1.0, "start_percent": 0.667, "end_percent": 1.0},
    )
    structure_rescale = builder.add("RescaleCFG", {"model": [structure_cfg, 0], "multiplier": 0.7})
    structure_model = builder.add(
        "ModelSamplingSD3", {"model": [structure_rescale, 0], "shift": 5.0}
    )
    shape_cfg = builder.add(
        "CFGOverride",
        {"model": [unet, 0], "cfg": 1.0, "start_percent": 0.769, "end_percent": 1.0},
    )
    shape_model = builder.add("RescaleCFG", {"model": [shape_cfg, 0], "multiplier": 0.5})
    return [structure_model, 0], [shape_model, 0]


def stage_outputs(stage: str) -> tuple[Link | None, Link, Link]:
    return [stage, 0], [stage, 1], [stage, 2]


def sampler(
    model: Link, seed: int, steps: int, scheduler: str, guidance: tuple[Link, Link, Link]
) -> dict:
    positive, negative, latent = guidance
    return _SAMPLER | {
        "model": model,
        "seed": seed,
        "steps": steps,
        "scheduler": scheduler,
        "positive": positive,
        "negative": negative,
        "latent_image": latent,
    }


def check_graph(nodes: dict[str, dict], object_info: dict) -> list[str]:
    problems: list[str] = []
    for node_id, node in nodes.items():
        class_type = node["class_type"]
        info = object_info.get(class_type)
        if info is None:
            problems.append(f"Node {node_id} uses unknown class {class_type!r}.")
            continue
        label = f"Node {node_id} ({class_type})"
        problems += _check_node(label, node["inputs"], info, nodes, object_info)
    return problems


def _check_node(
    label: str, inputs: dict, info: dict, nodes: dict[str, dict], object_info: dict
) -> list[str]:
    specs = info["required"] | info["optional"]
    fields = _dynamic_fields(specs, inputs)
    problems: list[str] = []
    for name, value in inputs.items():
        if name in fields:
            continue
        spec = specs.get(name)
        if spec is None:
            problems.append(f"{label} has unknown input {name!r}.")
            continue
        problem = _check_value(name, value, spec, nodes, object_info)
        if problem:
            problems.append(f"{label} {problem}")
    required = [*info["required"], *fields]
    problems += [
        f"{label} is missing required input {name!r}." for name in required if name not in inputs
    ]
    return problems


def _dynamic_fields(specs: dict, inputs: dict) -> list[str]:
    fields: list[str] = []
    for name, spec in specs.items():
        options = spec.get("dynamic")
        if options is None or inputs.get(name) not in options:
            continue
        fields += [f"{name}.{field}" for field in options[inputs[name]]]
    return fields


def _check_value(
    name: str, value: object, spec: dict, nodes: dict[str, dict], object_info: dict
) -> str | None:
    if "combo" in spec:
        return _check_choice(name, value, spec["combo"])
    if "dynamic" in spec:
        return _check_choice(name, value, list(spec["dynamic"]))
    accepted = spec["type"].split(",")
    if _is_link(value):
        return _check_link(name, value, accepted, nodes, object_info)
    literal = _LITERAL_TYPES.get(accepted[0])
    if literal is None or not _matches(value, literal):
        return f"input {name!r} expects {spec['type']}."
    return None


def _check_choice(name: str, value: object, choices: list[str]) -> str | None:
    if not choices and isinstance(value, str):
        return None
    if value in choices:
        return None
    return f"input {name!r} has unknown value {value!r}."


def _check_link(
    name: str, link: Link, accepted: list[str], nodes: dict[str, dict], object_info: dict
) -> str | None:
    source_id, index = link
    source = nodes.get(str(source_id))
    if source is None:
        return f"input {name!r} links to missing node {source_id}."
    outputs = object_info.get(source["class_type"], {}).get("output", [])
    if not 0 <= int(index) < len(outputs):
        return f"input {name!r} links to missing output {index} of node {source_id}."
    output_type = outputs[int(index)]
    if output_type not in accepted and "*" not in accepted:
        return f"input {name!r} expects {','.join(accepted)}, got {output_type}."
    return None


def _is_link(value: object) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 2
        and isinstance(value[0], str)
        and isinstance(value[1], int)
    )


def _matches(value: object, literal: tuple[type, ...]) -> bool:
    if isinstance(value, bool):
        return bool in literal
    return isinstance(value, literal)
