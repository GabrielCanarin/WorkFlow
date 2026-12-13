# Create 3D phase 2: image to basic 3D implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A "Create 3D" button opens a "Create 3D" workspace with a node canvas (Image card wired to a 3D card) and a 3D viewport. Generate runs background removal, Pixal3D and decimation on the managed engine and imports the mesh at real scale as a new version in the `WF Create` collection.

**Pull request:** one PR (tasks 1 to 9), on top of the phase 2 design commit.

**Architecture:** Pure rules (graph JSON, scale, version names, progress weights) in `core/`; HTTP, upload and a minimal WebSocket reader for progress in `runtime/` with no `bpy`; the canvas (node tree, sockets, cards) in a new `canvas/` package; the glTF import operator runs in `operators/` on the main thread, and placement, joining and versions run in `services/` with the data API only; thin operators; generation uses the existing single engine `Job` and a persistent completion timer (ADR 0007).

**Tech Stack:** Python 3.13 standard library (`json`, `urllib`, `socket`, `base64`, `struct`, `uuid`), numpy bundled with Blender (only in `services/`), Blender 5.2 node tree API, pytest, ruff.

**Spec:** `docs/superpowers/specs/2026-12-13-create-3d-stage-design.md`, section "Phase 2 decisions".

## Global Constraints

- Everything from the phase 1 plan still applies: English everywhere, layers, no `bpy` in `core/` or `runtime/`, workers never touch `bpy`, type hints, no comments beyond headers and why-lines, `bpy.app.online_access` is not needed (all traffic is to `127.0.0.1`).
- Names: tree `WF_CreateTree` (label "Create 3D"), sockets `WF_CreateSocketImage`, `WF_CreateSocketMesh`, nodes `WF_CreateNodeImage`, `WF_CreateNodeMesh`, operators `wf_create.open_canvas`, `wf_create.generate`, `wf_create.cancel_generation`, `wf_create.pick_version`, `wf_create.load_image`.
- Graph node and input names must exist in the pinned engine: tests check every built graph against `tests/wf_create/data/object_info.json`, captured from the installed engine (ComfyUI 0.48.0 at the pinned commit).
- Standard profile values come from the tested AZE graph: Pixal3D, structure 12 steps cfg 7.5, shape 20 steps, upsample to 1024 with 12 steps, `RemeshMesh` solid at 768 with 20 smoothing passes, `DecimateMesh` midpoint to the final faces. Light uses 512 without upsample and remesh 512; Strong uses 1536 and remesh 1024.
- The output GLB from ComfyUI is Y-up; Blender's glTF importer converts it to Z-up. Scale and placement happen after import, on the imported object only.
- Only the main thread imports, links or hides objects. Only the worker talks to the engine.
- One engine job at a time: Generate is locked while an install, start or generation runs.

## Review Focus

> **Changed after review on a real PC:** versions were dropped. Each Generate adds a new mesh to `WF Create` and leaves the earlier ones untouched; the user manages them in the outliner. `next_version`, `version_name`, `visible_versions`, `wf_create.pick_version`, the card's version list and the `wf_version` key no longer exist; `base_name` lives in `core/naming.py`. The version items below are kept as the original plan.

- A graph that names a node, input or combo value the engine does not have must fail in tests, not on the user's PC. Owned by Task 1.
- Cancel during a run must interrupt the engine, leave no half-imported object and let the next Generate start. Owned by Task 4 and Task 7.
- The `.blend` must reopen with the canvas, its cards, settings and versions intact, without the engine running. Owned by Task 5.
- Scale: a stage 1 reference of 1.8 m with the subject filling 50 % of the image height must give a 0.9 m mesh standing on the ground. Owned by Task 2 and Task 7.

  > **Changed after review on a real PC:** the Image card is always a file, with no stage 1 reference and no height. "Height (m)" lives on the 3D card (default 1.8, above 0): a Height of 0.9 must give a 0.9 m mesh standing on the ground (z = 0) at the 3D cursor taken when Generate is pressed. Owned by Task 2 and Task 7.
- Switching versions must leave exactly one version visible in viewport and render. Owned by Task 3 and Task 7.

---

### Task 1: Object info fixture and the image to mesh graph

**Files:**
- Create: `tests/wf_create/data/object_info.json` (captured by the controller through the Blender connection: for each node used, required and optional input names with their type or combo list, and output types), `addons/wf_create/core/graphs.py`, `tests/wf_create/test_graphs.py`

**Interfaces:**
- Consumes: `Profile` (phase 1).
- Produces: `@dataclass(frozen=True) class MeshRequest: image: str; remove_background: bool; final_faces: int; seed: int; prefix: str; profile: Profile`; `@dataclass(frozen=True) class Graph: nodes: dict[str, dict]; weights: dict[str, tuple[float, str]]; mesh_node: str; crop_node: str; mask_node: str`; `image_to_mesh(request: MeshRequest) -> Graph`; `check_graph(nodes: dict[str, dict], object_info: dict) -> list[str]` (problems: unknown class, unknown input, missing required input, link to a missing node or output index, combo value not in the list; dynamic combos such as `sign_mode` accept `key` plus `key.field` inputs).

- [ ] **Step 1:** Tests: `test_graph_passes_the_engine_check_for_every_profile` (parametrized LIGHT/STANDARD/STRONG, both background settings); `test_graph_without_background_removal_uses_the_image_alpha` (no `RemoveBackground`; crop masks come from `LoadImage` output 1); `test_graph_decimates_to_the_final_faces`; `test_graph_standard_upsamples_to_1024`; `test_graph_light_skips_upsample`; `test_graph_saves_glb_and_crop_with_the_prefix`; `test_weights_cover_only_existing_nodes_and_sum_to_one`; `test_check_graph_reports_unknown_input`; `test_check_graph_reports_bad_combo_value`; `test_check_graph_reports_dangling_link`.
- [ ] **Step 2:** Run `uv run pytest tests/wf_create/test_graphs.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement following the Standard values above. Crop with `ImageCropToMask` (1024, pad 1.1, black background). Save the crop for the card thumbnail and the full-size subject mask (`MaskToImage`) for the scale step, so the subject bounds are measured against the whole image height. Without background removal the mask is `InvertMask` of the `LoadImage` mask, which is `1 - alpha`. Weights match the AZE progress weights, normalized.
- [ ] **Step 4:** Run again. Expected: PASS.
- [ ] **Step 5:** Commit `feat(wf_create): build the image to mesh graph`.

### Task 2: Scale and placement rules

> **Changed after review on a real PC:** the mesh height is the 3D card's typed "Height (m)", so nothing is measured. `reference_height`, `subject_fraction`, `subject_height`, the full-size mask save (`MaskToImage` and its `SaveImage`, `Graph.mask_node`, `MeshResult.mask`), `services.subject.subject_rows`, `core.sources.ImageSource` and the `REFERENCE_STAGE` contract key no longer exist. Only `mesh_scale` remains in `core/scale.py`. The items below are kept as the original plan.

**Files:**
- Create: `addons/wf_create/core/scale.py`, `tests/wf_create/test_scale.py`

**Interfaces:**
- Produces: `reference_height(display_size: float, aspect: float, scale_z: float) -> float` (inverse of stage 1 `framing.place`: `display_size / max(1, aspect) * scale_z`); `subject_fraction(top_row: int, bottom_row: int, image_height: int) -> float` (rows of the first and last non-transparent row, inclusive; raises on an empty mask); `subject_height(reference: float | None, fraction: float, typed_height: float) -> float` (reference × fraction; without a reference the typed height is the subject height); `mesh_scale(mesh_height: float, target: float) -> float`.

- [ ] **Step 1:** Tests: `test_reference_height_inverts_stage_one_framing` (uses `wf_reference.core.framing.place` for a portrait and a landscape image); `test_subject_fraction_of_half_the_image`; `test_subject_fraction_rejects_an_empty_mask`; `test_subject_height_uses_the_reference_when_present`; `test_subject_height_uses_the_typed_height_without_reference`; `test_mesh_scale_rejects_a_flat_mesh`.
- [ ] **Step 2:** Run `uv run pytest tests/wf_create/test_scale.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run again. Expected: PASS.
- [ ] **Step 5:** Commit `feat(wf_create): scale rules for imported meshes`.

### Task 3: Version names

> **Changed after review on a real PC:** versions were dropped; only `base_name` remains, in `addons/wf_create/core/naming.py` with `tests/wf_create/test_naming.py`.

**Files:**
- Create: `addons/wf_create/core/versions.py`, `tests/wf_create/test_versions.py`

**Interfaces:**
- Produces: `next_version(existing: list[int]) -> int`; `version_name(base: str, version: int) -> str` (`"Shark v3"`); `base_name(image_path: str) -> str` (file stem, title case, underscores and dashes to spaces, at most 48 characters, `"Model"` when empty); `visible_versions(chosen: int, all_versions: list[int]) -> dict[int, bool]`.

- [ ] **Step 1:** Tests for each function, including gaps (`[1, 3]` → 4) and a chosen version that no longer exists (all hidden but the newest).
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `feat(wf_create): version names for generated meshes`.

### Task 4: Engine client and generation run

**Files:**
- Create: `addons/wf_create/runtime/comfy.py`, `addons/wf_create/runtime/websocket.py`, `addons/wf_create/runtime/generation.py`, `tests/wf_create/test_comfy.py`, `tests/wf_create/test_generation.py`; Modify: `tests/wf_create/fake_engine.py` (upload, prompt, history, interrupt, view and a WebSocket endpoint)

**Interfaces:**
- Consumes: `Graph` (Task 1), `EngineSession.port`, `Report`, `Cancelled`.
- Produces: `class ComfyClient(port: int)` with `upload_image(path: Path) -> str` (multipart to `/upload/image`, returns the stored name), `queue(nodes: dict, client_id: str) -> str` (prompt id; raises `EngineError` with the engine's node error text), `history(prompt_id: str) -> dict | None`, `interrupt() -> None`; `class ProgressSocket` (`connect(port, client_id)`, `events(timeout: float) -> Iterator[dict]`, text frames only, answers pings, closes cleanly); `@dataclass(frozen=True) class MeshResult: glb: Path; crop: Path; mask: Path`; `run_mesh(client: ComfyClient, graph: Graph, image: Path, output_root: Path, report: Report, cancelled: Cancelled) -> MeshResult` (uploads, queues, reports progress from `executing` and `progress` events with the graph weights, falls back to polling `history` every second when the socket drops, calls `interrupt` and raises `GenerationCancelled` on cancel, raises `GenerationError` with the engine message on `execution_error`).

- [ ] **Step 1:** Tests against the fake engine: `test_upload_returns_the_stored_name`; `test_queue_raises_with_the_node_error`; `test_run_mesh_reports_weighted_progress_and_returns_the_files`; `test_run_mesh_falls_back_to_history_when_the_socket_drops`; `test_run_mesh_interrupts_on_cancel`; `test_run_mesh_raises_on_execution_error`; `test_websocket_reads_fragmented_and_masked_frames` (unit test on the frame parser).
- [ ] **Step 2:** Run `uv run pytest tests/wf_create/test_comfy.py tests/wf_create/test_generation.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement. All requests use the proxy-free opener from `runtime/engine.py`. Output paths are resolved with `inside_real_root` against the engine output folder.
- [ ] **Step 4:** Run again. Expected: PASS.
- [ ] **Step 5:** Commit `feat(wf_create): run the mesh graph on the engine`.

### Task 5: Canvas node tree and cards

**Files:**
- Create: `addons/wf_create/canvas/__init__.py`, `addons/wf_create/canvas/tree.py`, `addons/wf_create/canvas/cards.py`, `tests/wf_create/test_canvas.py`; Modify: `addons/wf_create/__init__.py` (register `canvas` after `properties`)

**Interfaces:**
- Produces: `WF_CreateTree` (`bl_icon = "MESH_MONKEY"`); sockets with fixed colors; `WF_CreateNodeImage` with `source` enum (`REFERENCE`, `FILE`), `reference` pointer to an object (poll: empty with `wf_stage == "reference"`), `image_path` (file path), `remove_background` (default true), `height` (meters, default 1.8, shown only for `FILE`); `WF_CreateNodeMesh` with `final_faces` (5,000 to 300,000, default 30,000), `versions` (collection of `version: int`, `object: Object`), `chosen` (int), `status` and `error` strings; `ensure_canvas(blend_data) -> NodeTree` (creates "Create 3D" with one Image card linked to one 3D card when missing, otherwise returns it untouched); `image_source(node) -> tuple[Path, float | None, float]` (path, reference height or `None`, typed height).

- [ ] **Step 1:** Tests with the `registered` fixture: `test_ensure_canvas_creates_image_wired_to_mesh`; `test_ensure_canvas_keeps_an_existing_tree`; `test_canvas_survives_save_and_reload` (save to `tmp_path`, `bpy.ops.wm.open_mainfile`, check cards, settings and a version entry); `test_reference_poll_accepts_only_stage_one_empties`; `test_image_source_reads_the_reference_height`.
- [ ] **Step 2:** Run `uv run pytest tests/wf_create/test_canvas.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement. `draw_buttons` stays short: Image shows the thumbnail (a `bpy.utils.previews` collection freed on unregister), source, picker and the two settings; 3D shows Final faces, Generate or progress with Cancel, the version list as a row of buttons and a one-line error.
- [ ] **Step 4:** Run again. Expected: PASS.
- [ ] **Step 5:** Commit `feat(wf_create): canvas with image and 3D cards`.

### Task 6: Create 3D workspace and sidebar button

**Files:**
- Create: `addons/wf_create/operators/open_canvas.py`, `tests/wf_create/test_open_canvas.py`; Modify: `addons/wf_create/ui/panel.py` (a large "Create 3D" button at the top, enabled when the engine is installed), `addons/wf_create/operators/__init__.py`

**Interfaces:**
- Produces: `wf_create.open_canvas`: switches to the "Create 3D" workspace when it exists; otherwise duplicates the current workspace, renames it, splits its largest 3D view vertically at 45 %, turns the left area into a node editor showing `WF_CreateTree` with the canvas from `ensure_canvas`, and frames all nodes.

- [ ] **Step 1:** Tests in background Blender where possible: `test_open_canvas_reuses_the_workspace`; `test_open_canvas_creates_the_canvas_tree`. The area split needs a window; it is checked on the real PC in Task 9.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement with `context.temp_override` for the workspace and screen operators.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `feat(wf_create): open the Create 3D workspace`.

### Task 7: Generate, cancel, import and versions

**Files:**
- Create: `addons/wf_create/operators/generate.py`, `addons/wf_create/operators/versions.py`, `addons/wf_create/services/__init__.py`, `addons/wf_create/services/importer.py`, `addons/wf_create/services/subject.py`, `tests/wf_create/test_generate.py`, `tests/wf_create/test_importer.py`; Modify: `addons/wf_create/state.py` (a `start_generation` next to `launch_engine` that starts the engine first when it is off), `addons/wf_create/completion.py` (follow-up receives the job result)

**Interfaces:**
- Consumes: Tasks 1 to 5.
- Produces: `state.start_generation(request: MeshRequest, image: Path, profile: Profile) -> None` (raises `RuntimeError` with a user sentence when the engine is not ready or a job runs); `services.subject.mask_rows(path: Path) -> tuple[int, int, int]` (top, bottom, height of the white subject in the saved full-size mask, via `bpy.data.images.load` and numpy, image removed afterwards); `operators.generate.import_glb(context, path) -> list[bpy.types.Object]` (the glTF import operator under `temp_override`, the only `bpy.ops` call); `services.importer.place_version(objects: list[bpy.types.Object], node, scene) -> bpy.types.Object` (join into one mesh with `bmesh` when the file has several, apply scale from Task 2, origin at the bottom center, location at the reference or the 3D cursor, link to `WF Create`, set contract keys plus `wf_version`, hide the other versions); `wf_create.generate(node_name)`, `wf_create.cancel_generation`, `wf_create.pick_version(node_name, version)`.

- [ ] **Step 1:** Tests: `test_generate_refuses_when_core_models_are_missing`; `test_generate_starts_one_job_and_locks_the_button`; `test_cancel_interrupts_and_imports_nothing` (fake engine); `test_import_version_scales_and_stands_on_the_ground` (a cube GLB exported inside the test to `tmp_path`, never committed; reference of 1.8 m, fraction 0.5 → height 0.9, min z 0); `test_import_version_sets_the_contract`; `test_pick_version_leaves_one_visible`; `test_generate_end_to_end_with_the_fake_engine` (the test exports the GLB and writes the crop PNG before the fake engine serves them).
- [ ] **Step 2:** Run `uv run pytest tests/wf_create/test_generate.py tests/wf_create/test_importer.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement. Errors map to one sentence with an action: out of memory ("Out of video memory. Close other GPU apps and try again."), engine not ready, image missing.
- [ ] **Step 4:** Run again, then the whole suite `uv run pytest`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(wf_create): generate a mesh version from the canvas`.

### Task 8: Docs

**Files:**
- Modify: `docs/pipeline.md` (stage 2: phase 2 done), `docs/guides/getting-started.md` (a "Creating your first 3D model" section), `README.md` and `README.pt-BR.md` (stage 2 line), spec status line for phase 2.

- [ ] **Step 1:** Write the docs. Keep the README pair in sync (`tests/test_readme.py`).
- [ ] **Step 2:** Run `uv run pytest tests/test_readme.py && uv run ruff check . && uv run ruff format --check .`. Expected: PASS.
- [ ] **Step 3:** Commit `docs(wf_create): document image to 3D`.

### Task 9: Done criterion on a real Windows PC

- [ ] **Step 1:** Build with `uv run python scripts/build.py wf_create`, install the zip in Blender 5.3 on the test PC through the Blender connection.
- [ ] **Step 2:** Open the canvas from the sidebar; check the workspace layout with a screenshot.
- [ ] **Step 3:** Run the four test images (shark, car, lantern, witch) with default settings; record the time of each run and the face count.
- [ ] **Step 4:** Check scale against a stage 1 reference, the version switch, cancel in the middle of a run and reopening the saved `.blend`.
- [ ] **Step 5:** Done when each image becomes a mesh in under 2 minutes. Put the timings table in the PR.
