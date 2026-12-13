# ComfyUI API graph that paints an existing mesh with UltraTex (FLUX.2 Klein 9B + LoRAs) and bakes
# AO: unwrap, render world normals from 6 views, paint each view, bake the views back onto the UV.
from dataclasses import dataclass
from enum import StrEnum

from .graphs import GraphBuilder

VIEW_SIZE = 1024
TEXTURE_SIZES = (1024, 2048, 4096)
_UNET = "flux-2-klein-base-9b_int8_convrot.safetensors"
_DISTILL = "flux-2-klein-9b_distill_lora_avg_rank_345_bf16.safetensors"
_ALBEDO = "ultratex_flux2_klein_9b_albedo_lora_bf16.safetensors"
_METAL_ROUGH = "ultratex_flux2_klein_9b_metallic_roughness_lora_bf16.safetensors"
_EMPTY_PROMPT = "flux-2-klein-9b_empty_prompt.safetensors"
_VAE = "ultratex_flux2_vae_fp32.safetensors"
_BACKGROUND_MODEL = "birefnet.safetensors"
_VIEWS = 6
_COLOR_STEPS = 4
_METAL_ROUGH_STEPS = 8
_METAL_ROUGH_SEED_OFFSET = 3
_SAMPLER = {"cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}


class MapKind(StrEnum):
    COLOR = "COLOR"
    METAL = "METAL"
    ROUGHNESS = "ROUGHNESS"
    AO = "AO"


_PAINTED = frozenset({MapKind.COLOR, MapKind.METAL, MapKind.ROUGHNESS})


@dataclass(frozen=True)
class TextureRequest:
    maps: frozenset[MapKind]
    size: int
    seed: int
    prefix: str
    unwrap: bool = True

    def __post_init__(self) -> None:
        if not self.maps:
            raise ValueError("Pick at least one map to make.")
        if self.size not in TEXTURE_SIZES:
            raise ValueError(f"Texture size must be one of {TEXTURE_SIZES}, got {self.size}.")


@dataclass(frozen=True)
class TextureGraph:
    nodes: dict[str, dict]
    weights: dict[str, tuple[float, str]]
    map_nodes: dict[MapKind, str]
    mesh_node: str | None


def texture_graph(request: TextureRequest) -> TextureGraph:
    builder = GraphBuilder()
    # The engine names the uploaded mesh; the run fills it in before queueing the graph.
    loaded = builder.add(
        "Load3DAdvanced",
        {"model_file": "", "viewport_state": {}, "width": VIEW_SIZE, "height": VIEW_SIZE},
    )
    mesh = builder.add("Get3DComponents", {"model_3d": [loaded, 0]})
    unwrapped, saved_mesh = mesh, None
    # A mesh that already has a UV keeps it, so maps made earlier still line up with it.
    if request.unwrap:
        unwrapped = builder.add(
            "UnwrapMesh",
            {
                "mesh": [mesh, 0],
                "segmenter": "pec",
                "resolution": request.size,
                "padding": request.size // 512,
                "weld_distance": 0.0,
            },
            1.0,
            "Unwrapping the mesh",
        )
        saved_mesh = builder.add(
            "SaveGLB", {"mesh": [unwrapped, 0], "filename_prefix": f"{request.prefix}_mesh"}
        )
    map_nodes: dict[MapKind, str] = {}
    if request.maps & _PAINTED:
        map_nodes |= _painted_maps(builder, request, unwrapped)
    if MapKind.AO in request.maps:
        occlusion = builder.add(
            "BakeAmbientOcclusion",
            {
                "low_poly": [unwrapped, 0],
                "high_poly": [mesh, 0],
                "resolution": request.size,
                "samples": 64,
                "max_distance": 0.5,
                "strength": 1.0,
                "bias": 0.01,
            },
            1.0,
            "Baking ambient occlusion",
        )
        map_nodes[MapKind.AO] = _save(builder, [occlusion, 0], request.prefix, MapKind.AO)
    return TextureGraph(
        nodes=builder.nodes,
        weights=builder.normalized_weights(),
        map_nodes=map_nodes,
        mesh_node=saved_mesh,
    )


def _painted_maps(builder: GraphBuilder, request: TextureRequest, mesh: str) -> dict[MapKind, str]:
    camera = builder.add(
        "CreateCameraInfo",
        {
            "mode": "orbit",
            "mode.yaw": 0.0,
            "mode.pitch": 0.0,
            "mode.distance": 1.6,
            "target_x": 0.0,
            "target_y": 0.0,
            "target_z": 0.0,
            "roll": 0.0,
            "fov": 35.0,
            "zoom": 1.0,
            "camera_type": "perspective",
            "mesh": [mesh, 0],
        },
    )
    cameras = builder.add(
        "CreateCameraOrbit",
        {
            "camera_info": [camera, 0],
            "count": 4,
            "yaw": 360.0,
            "pitch": 0.0,
            "poles": "top and bottom",
        },
    )
    normals = builder.add(
        "RenderMesh",
        {
            "mesh": [mesh, 0],
            "mode": "world normal",
            "width": VIEW_SIZE,
            "height": VIEW_SIZE,
            "background": "#ffffff",
            "camera_info": [cameras, 0],
        },
        1.0,
        "Drawing the mesh views",
    )
    unet = builder.add(
        "UNETLoader", {"unet_name": _UNET, "weight_dtype": "default"}, 2.0, "Loading UltraTex"
    )
    sparse = builder.add(
        "BlockSparseAttention",
        {
            "model": [unet, 0],
            "selection": "sla",
            "selection.keep_percent": 20.0,
            "start_percent": 0.0,
            "end_percent": 1.0,
            "dense_blocks": "",
            "min_tokens": 12288,
            "extra_tokens": 256,
            "sink_conditioning": "exact_kv_and_rows",
            "verbose": False,
        },
    )
    empty = builder.add("ConditioningLoader", {"conditioning_name": _EMPTY_PROMPT})
    vae = builder.add("VAELoader", {"vae_name": _VAE})
    # The engine names the uploaded image; the run fills it in before queueing the graph.
    image = builder.add("LoadImage", {"image": ""})
    padded = builder.add(
        "ResizeAndPadImage",
        {
            "image": [image, 0],
            "target_width": VIEW_SIZE,
            "target_height": VIEW_SIZE,
            "padding_color": "white",
            "interpolation": "area",
        },
    )
    remover = builder.add("LoadBackgroundRemovalModel", {"bg_removal_name": _BACKGROUND_MODEL})
    subject = builder.add(
        "RemoveBackground", {"bg_removal_model": [remover, 0], "image": [padded, 0]}
    )
    condition = builder.add(
        "UltraTexConditioning",
        {
            "conditioning": [empty, 0],
            "vae": [vae, 0],
            "normals": [normals, 0],
            "masks": [normals, 1],
            "reference": [padded, 0],
            "reference_mask": [subject, 0],
            "extra_views": "off",
        },
    )
    latent = builder.add(
        "EmptyFlux2LatentImage", {"width": VIEW_SIZE, "height": VIEW_SIZE, "batch_size": _VIEWS}
    )
    paint = _Painter(builder, mesh, cameras, condition, latent, vae, request.size)
    saved: dict[MapKind, str] = {}
    if MapKind.COLOR in request.maps:
        distill = _lora(builder, [sparse, 0], _DISTILL, 0.5)
        albedo = _lora(builder, [distill, 0], _ALBEDO, 1.0)
        baked = paint(albedo, request.seed, _COLOR_STEPS, "color")
        saved[MapKind.COLOR] = _save(builder, [baked, 0], request.prefix, MapKind.COLOR)
    metal_rough = request.maps & {MapKind.METAL, MapKind.ROUGHNESS}
    if metal_rough:
        model = _lora(builder, [sparse, 0], _METAL_ROUGH, 1.0)
        seed = request.seed + _METAL_ROUGH_SEED_OFFSET
        baked = paint(model, seed, _METAL_ROUGH_STEPS, "metal and roughness")
        # The metallic/roughness LoRA paints glTF ORM colours: roughness in green, metal in blue.
        channels = builder.add("SplitImageChannels", {"image": [baked, 0]})
        for kind, index in ((MapKind.ROUGHNESS, 1), (MapKind.METAL, 2)):
            if kind in metal_rough:
                saved[kind] = _save(builder, [channels, index], request.prefix, kind)
    return saved


class _Painter:
    def __init__(  # noqa: PLR0913, PLR0917 - the shared nodes every painted map reuses
        self,
        builder: GraphBuilder,
        mesh: str,
        cameras: str,
        condition: str,
        latent: str,
        vae: str,
        size: int,
    ) -> None:
        self.builder = builder
        self.mesh = mesh
        self.cameras = cameras
        self.condition = condition
        self.latent = latent
        self.vae = vae
        self.size = size

    def __call__(self, model: str, seed: int, steps: int, what: str) -> str:
        sampled = self.builder.add(
            "KSampler",
            {
                "model": [model, 0],
                "positive": [self.condition, 0],
                "negative": [self.condition, 0],
                "latent_image": [self.latent, 0],
                "seed": seed,
                "steps": steps,
                **_SAMPLER,
            },
            float(steps),
            f"Painting the {what}",
        )
        decoded = self.builder.add("VAEDecode", {"samples": [sampled, 0], "vae": [self.vae, 0]})
        return self.builder.add(
            "BakeTextureFromViews",
            {
                "mesh": [self.mesh, 0],
                "images": [decoded, 0],
                "camera_info": [self.cameras, 0],
                "resolution": self.size,
                "blend_exponent": 4.0,
                "fill_unseen": True,
            },
            1.0,
            f"Baking the {what} onto the UV",
        )


def _lora(builder: GraphBuilder, model: list, name: str, strength: float) -> str:
    return builder.add(
        "LoraLoaderModelOnly", {"model": model, "lora_name": name, "strength_model": strength}
    )


def _save(builder: GraphBuilder, image: list, prefix: str, kind: MapKind) -> str:
    return builder.add(
        "SaveImage", {"images": image, "filename_prefix": f"{prefix}_{kind.value.lower()}"}
    )
