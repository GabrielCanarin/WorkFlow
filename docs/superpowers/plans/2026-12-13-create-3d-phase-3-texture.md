# Create 3D phase 3: texture implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Texture card, wired after the 3D card, paints the mesh selected in the scene with UltraTex. Its Generate unwraps the mesh, paints the ticked maps (Color, Metal, Roughness) and bakes AO, then swaps the object's mesh for the UV-unwrapped copy and gives it a PBR material whose PNGs live in `textures/<object>/` beside the `.blend`.

**Pull request:** one PR (tasks 1 to 8), on top of `main` after phase 2.

**Architecture:** Same layers as phase 2. The texture graph, map names and file names are pure rules in `core/`. The engine run is generalized in `runtime/` so the mesh and texture runs share upload, queue, progress, cancel and output lookup. The new card lives in `canvas/`. Export and import of the GLB run in `operators/` on the main thread. Mesh swap, images and material are built in `services/` with the data API only.

**Tech Stack:** Python 3.13 standard library, Blender 5.2 data API, pytest, ruff.

**Spec:** `docs/superpowers/specs/2026-12-13-create-3d-stage-design.md`, section "Phase 3 decisions (texture)".

## Global Constraints

- Everything from the phase 1 and phase 2 plans still applies: English everywhere, layers, no `bpy` in `core/` or `runtime/`, workers never touch `bpy`, type hints, no comments beyond headers and why-lines.
- Names: node `WF_CreateNodeTexture` (label "Texture"), operators `wf_create.generate_texture` and the existing `wf_create.cancel_generation` (by token), service `services/texture.py`, graph module `core/texture_graph.py`, maps `MapKind` = `COLOR`, `METAL`, `ROUGHNESS`, `AO`.
- UltraTex values come from the tested AZE graph and the official template: Klein 9B base int8 with `BlockSparseAttention` (sla, keep 20 %), distill LoRA at 0.5, albedo LoRA at 1.0 on top of the distill, metallic/roughness LoRA at 1.0 on the sparse model, views 1024 px, orbit of 4 plus top and bottom at distance 1.6 and fov 35, color 4 steps, metal/roughness 8 steps, euler simple, cfg 1, bake blend exponent 4 with fill.
- Graph node, input and combo names must pass `check_graph` against `tests/wf_create/data/object_info.json`, extended with the new nodes captured from the installed engine.
- Only the main thread exports, imports, swaps mesh data or touches images and materials. Only the worker talks to the engine.
- One engine job at a time: mesh and texture runs lock each other.

## Review Focus

- A graph that names a node, input or combo value the engine does not have must fail in tests. Owned by Task 2.
- Unticked maps must not appear in the graph; AO alone must not load the Klein model. Owned by Task 2.
- Cancel during a texture run leaves the selected object exactly as it was. Owned by Task 4 and Task 7.
- The swapped mesh must keep the object's name, transform, collection, `wf_*` keys and world position. Owned by Task 6.
- An unsaved `.blend` packs the images; a saved one writes `textures/<object>/` and reloads images already loaded from the same paths. Owned by Task 6.

---

### Task 1: UltraTex models in the manifest

**Files:** Modify `addons/wf_create/engine.toml`, `tests/wf_create/test_manifest.py`.

Add six `[[models]]` entries, tier `CORE`, all profiles, licence `FLUX Non-Commercial` (VAE and empty prompt included), from `https://huggingface.co/Comfy-Org/UltraTex/resolve/42368baa82740df7888146a94989eb9f566651bd/<path>`:

| id | path | size | sha256 | target |
|---|---|---|---|---|
| klein9b_int8 | diffusion_models/flux-2-klein-base-9b_int8_convrot.safetensors | 9439884541 | 6cb081e6ad1bc876f5edaf757ce36ec1419969e8b97e6dc0771cd3ff7d864771 | ComfyUI/models/diffusion_models/ |
| klein9b_distill_lora | loras/flux-2-klein-9b_distill_lora_avg_rank_345_bf16.safetensors | 1955413970 | a9a237e964289a842db1d900c46fb949d15cab9b46f87c950e6b53454fb3d882 | ComfyUI/models/loras/ |
| ultratex_albedo_lora | loras/ultratex_flux2_klein_9b_albedo_lora_bf16.safetensors | 478172752 | 3b1915177a81bc2ab43f501355bf39113df0128e6cbc6fedf8b8621d5e06a01c | ComfyUI/models/loras/ |
| ultratex_mr_lora | loras/ultratex_flux2_klein_9b_metallic_roughness_lora_bf16.safetensors | 478172752 | 13e94f5a30a789b1e3e76d8c96cbba5f52fb2f68411e56377f382e145da23fc1 | ComfyUI/models/loras/ |
| ultratex_vae | vae/ultratex_flux2_vae_fp32.safetensors | 336211292 | 48d3b69e2c4667ea8d26972d67b28cdf4e0d63fa25b39dd2bb2849041ddc5a1f | ComfyUI/models/vae/ |
| klein9b_empty_prompt | embeddings/flux-2-klein-9b_empty_prompt.safetensors | 25170136 | e669c60cb10b22a71b4fd5b7150595cc95090bd7958abe4a8e6917a482957de7 | ComfyUI/models/embeddings/ |

- [ ] Test `test_manifest_pins_the_ultratex_models` (ids present, CORE, every profile, commit-pinned URL). Fail, add entries, pass. Commit `feat(wf_create): pin the UltraTex models`.

### Task 2: Texture graph

**Files:** Extend `tests/wf_create/data/object_info.json` (captured by the controller from the installed engine for `Load3DAdvanced`, `Get3DComponents`, `UnwrapMesh`, `CreateCameraInfo`, `CreateCameraOrbit`, `RenderMesh`, `BlockSparseAttention`, `LoraLoaderModelOnly`, `ConditioningLoader`, `ResizeAndPadImage`, `UltraTexConditioning`, `EmptyFlux2LatentImage`, `VAEDecode`, `BakeTextureFromViews`, `SplitImageChannels`, `BakeAmbientOcclusion`). Create `addons/wf_create/core/texture_graph.py`, `tests/wf_create/test_texture_graph.py`.

**Interfaces:** `class MapKind(StrEnum)`; `@dataclass(frozen=True) class TextureRequest: maps: frozenset[MapKind]; size: int; seed: int; prefix: str`; `@dataclass(frozen=True) class TextureGraph: nodes: dict[str, dict]; weights: dict[str, tuple[float, str]]; map_nodes: dict[MapKind, str]; mesh_node: str`; `texture_graph(request) -> TextureGraph`. The graph's `Load3DAdvanced.model_file` and `LoadImage.image` are placeholders filled by the runtime.

- [ ] Tests: passes `check_graph` for every non-empty map subset; only AO has no `UNETLoader`; only color has no metal/roughness sampler; metal without roughness saves split channel 2 only; sizes 1024/2048/4096 reach `UnwrapMesh` and both bakes; GLB saved with the prefix; weights cover existing nodes and sum to one; empty map set raises `ValueError`.
- [ ] Fail, implement, pass. Commit `feat(wf_create): build the UltraTex texture graph`.

### Task 3: Texture files and names

**Files:** Create `addons/wf_create/core/texture_files.py`, `tests/wf_create/test_texture_files.py`.

**Interfaces:** `map_file_name(object_name, kind) -> str` (`T_<safe name>_BaseColor.png`, `_Metallic`, `_Roughness`, `_AO`; unsafe path characters become `_`); `texture_folder(blend_path: str, object_name) -> Path | None` (`None` when the `.blend` was never saved); `material_name(object_name) -> str`.

- [ ] Tests, fail, implement, pass. Commit `feat(wf_create): name texture files beside the blend`.

### Task 4: Shared engine run

**Files:** Modify `addons/wf_create/runtime/comfy.py`, `addons/wf_create/runtime/generation.py`, `tests/wf_create/test_generation.py`, `tests/wf_create/fake_comfy.py`, `tests/wf_create/test_comfy.py`.

**Interfaces:** `ComfyClient.upload_image(path, subfolder=UPLOAD_SUBFOLDER)` and `ComfyClient.upload_model(path) -> str` (posts to `/upload/image` with `subfolder=3d`, returns the `3d/<name>` path `Load3DAdvanced` reads); `run_graph(client, nodes, weights, output_root, report, cancelled, *, timeout, poll_seconds) -> dict[str, object]` (queue, follow, cancel, return history outputs); `output_file(outputs, node_id, keys, what, output_root) -> Path`; `run_mesh` keeps its signature and uses them; `run_texture(client, graph, mesh, image, output_root, report, cancelled) -> TextureResult(glb: Path, maps: dict[MapKind, Path])`.

- [ ] Tests: model upload path; texture run fills both placeholders and returns every ticked map; cancel before queue and during the run raises `GenerationCancelled` and interrupts; a missing map output raises `GenerationError`; all phase 2 generation tests still pass.
- [ ] Fail, implement, pass. Commit `refactor(wf_create): share the engine run between mesh and texture`.

### Task 5: Texture card

**Files:** Modify `addons/wf_create/canvas/cards.py`, `addons/wf_create/canvas/tree.py`, `addons/wf_create/__init__.py` (register), `tests/wf_create/test_canvas.py`.

The card has a Mesh input socket, `size` enum (`1024`, `2048`, `4096`, labels 1K/2K/4K, default `2048`), `map_color`, `map_metal`, `map_roughness`, `map_ao` (all `True`), `run_token`, `error`. It draws the size row, the four checkboxes in two rows, "Paints the selected mesh", then Generate (or progress and Cancel while its run is going) and the error. `ensure_canvas` creates `Image -> 3D -> Texture` and adds and wires a missing Texture card in a canvas saved by phase 2.

- [ ] Tests: new canvas has three wired cards; a phase 2 canvas gains a wired Texture card once; defaults; settings survive save and reload. Fail, implement, pass. Commit `feat(wf_create): add the Texture card`.

### Task 6: Apply the texture in the scene

**Files:** Create `addons/wf_create/services/texture.py`, `tests/wf_create/test_texture_service.py`.

**Interfaces:** `swap_mesh(obj, new_mesh, offset: Vector) -> None` (moves the new mesh by the export offset, swaps `obj.data`, removes the old mesh when it has no users, keeps name, transform, collections and custom keys); `store_maps(maps: dict[MapKind, Path], obj_name, blend_path) -> dict[MapKind, bpy.types.Image]` (copies to the texture folder and loads or reloads, or loads and packs when unsaved); `build_material(obj, images) -> bpy.types.Material` (replaces the object's materials with `M_<object>`; Non-Color for metal, roughness, AO; AO into a `glTF Material Output` group's `Occlusion`).

- [ ] Tests: swap keeps identity and world bounds; unsaved blend packs images; saved blend writes files and reloads on a second run without duplicate datablocks; only ticked maps are linked; AO does not feed the BSDF. Fail, implement, pass. Commit `feat(wf_create): put the generated texture on the mesh`.

### Task 7: Generate texture operator and state

**Files:** Create `addons/wf_create/operators/generate_texture.py`; modify `addons/wf_create/state.py`, `addons/wf_create/operators/cancel_generation.py`, `addons/wf_create/operators/__init__.py`, `tests/wf_create/test_generate_texture.py`.

The operator checks a selected mesh object and at least one ticked map, resolves the image (`wf_source_image`, else the upstream Image card), exports the evaluated mesh in local coordinates, centred on its bounds, with no material, to the run folder (`bpy.ops.export_scene.gltf`, selection only, Y-up), starts `state.start_texture(...)` tagged with the card's token and registers a completion that, on success and only for the same `.blend` and object, imports the GLB, calls `swap_mesh`, `store_maps` and `build_material`, removes import leftovers and reports. A failure or cancel leaves the object untouched and shows the error line.

- [ ] Tests (fake engine): locked without selection or maps; success swaps mesh and builds the material; cancel imports nothing; object deleted mid-run reports and changes nothing; mesh and texture runs lock each other. Fail, implement, pass. Commit `feat(wf_create): texture the selected mesh from the canvas`.

### Task 8: Docs and real PC check

**Files:** `docs/pipeline.md`, `docs/guides/getting-started.md`, README sections if they list the cards.

- [ ] Describe the Texture card and the `textures/` folder. Commit `docs(wf_create): describe texturing a mesh`.
- [ ] On a real Windows PC: models download or are reused, the car comes out black and the lantern brass, AO alone runs without the image model, 4K works on 12 GB, cancel leaves the mesh untouched. Record times in the PR.
