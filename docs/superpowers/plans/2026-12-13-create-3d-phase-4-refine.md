# Create 3D phase 4: automatic refinement implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** With Refine on (default), the 3D card makes the Pixal3D mesh, lets a judge pick Hi3D (organic) or Direct3D (hard), refines the mesh with it up to 1,000,000 faces and puts only the refined mesh in `High Poly`.

**Pull request:** one PR (tasks 1 to 7), on top of `main` after phase 3.

**Architecture:** Same layers. The judge prompt, verdict parsing, refiner choice per profile and both graphs are pure rules in `core/`. The two-graph run, the model release between them and the mesh upload live in `runtime/`. The 3D card gains one property; the operator only passes it on and records which refiner ran.

**Spec:** `docs/superpowers/specs/2026-12-13-create-3d-stage-design.md`, section "Phase 4 decisions (refinement)".

## Global Constraints

- Everything from the earlier plans still applies: English everywhere, layers, no `bpy` in `core/` or `runtime/`, workers never touch `bpy`, type hints, no comments beyond headers and why-lines.
- Graph node, input and combo names must pass `check_graph` against `tests/wf_create/data/object_info.json`, extended with `TextGenerate`, `PreviewAny`, the `Direct3DV3*` nodes and the `Hi3D*` nodes captured from the installed engine.
- Values come from the tests on a real Windows PC (`ComfyUI-Testes/testes/tres_d.py`): Direct3D 8 steps, cfg 4, euler simple, 1024 then 1536 int8; Hi3D 25 steps, heun, match input, debris 0.005; judge with sampling off, 8 tokens.
- The cap is one constant, `REFINED_FACE_CAP = 1_000_000`.

## Review Focus

- Light never loads the judge or Direct3D. Owned by Task 3.
- An unknown judge answer falls back to Hi3D, never to an error. Owned by Task 3.
- Cancel between the two graphs or inside either one imports nothing. Owned by Task 4.
- The engine frees its models between the graphs. Owned by Task 4.
- With Refine off the 3D card produces exactly the phase 2 graph. Owned by Task 3.

---

### Task 1: Hi3D node and refinement models in the manifest

**Files:** `addons/wf_create/engine.toml`, `tests/wf_create/test_manifest.py`.

- [x] Add the `ComfyUI-Hi3D` node (codeload zip of github.com/Susanoo1337/ComfyUi-Hi3Dv1.0 at `dc7addcca2c15f7a792a5b4073d48176a558810d`, `requirements = true`, licence "Hi3D Open License 1.0").
- [x] Add the models, tier `CORE`, pinned by revision, with size and SHA-256 (values in the spec's research notes): Hi3D transformer 512 + config, VAE + config, DINOv2-large, CLIP ViT-L/14 on every profile; Direct3D 1024 and 1536 int8, DINOv3 ViT-H and the judge on Standard and Strong; Hi3D transformer 1024 + config on Strong. Targets follow the Hi3D README folders (`diffusion_models/hi3d/transformer_512/model.safetensors` ...).
- [x] Test: counts per profile and that every new file is pinned by revision. Commit `feat(wf_create): pin the refinement models`.

### Task 2: Engine node schemas

**Files:** `tests/wf_create/data/object_info.json`.

- [x] Capture `TextGenerate`, `PreviewAny`, `Direct3DV3Conditioning`, `Direct3DV3UpsampleStage`, `Direct3DV3Decode`, `Hi3DConditioning`, `Hi3DTransformerLoader`, `Hi3DVAELoader`, `Hi3DRefineMesh` from an engine with the node installed; fill model combos with the manifest names. Commit with Task 3.

### Task 3: Judge and refine graphs

**Files:** `addons/wf_create/core/refine.py` (new), `addons/wf_create/core/graphs.py`, tests `test_refine_graph.py`, `test_graphs.py`.

- [x] `Refiner` StrEnum (`HI3D`, `DIRECT3D`), `parse_verdict(text) -> Refiner`, `uses_judge(profile)`.
- [x] `MeshRequest.refine: bool`. With refine, `image_to_mesh` skips `DecimateMesh`, saves the clean mesh and, when the profile uses the judge, adds `CLIPLoader` + `TextGenerate` on the cleaned image and a `PreviewAny`; `Graph.judge_node` names it.
- [x] `refine_graph(request, refiner, separator) -> RefineGraph` for graph 2 per the spec (model subfolders named with the engine's path separator), with `DecimateMesh` to the cap after Direct3D.
- [x] Tests: Light has no judge; refine off equals phase 2; every graph passes `check_graph`. Commit `feat(wf_create): build the judge and refine graphs`.

### Task 4: Two-graph run

**Files:** `addons/wf_create/runtime/comfy.py`, `addons/wf_create/runtime/generation.py`, `addons/wf_create/state.py`, tests `test_comfy.py`, `test_generation.py`.

- [x] `ComfyClient.free()` posts `/free` with `unload_models` and `free_memory`.
- [x] `run_mesh` with refine: graph 1 (progress 0 to 0.4), read the judge text, `free()`, upload the clean mesh, graph 2 (0.4 to 1); `MeshResult.refiner`.
- [x] Tests with the fake engine: both graphs queued in order, free called between, cancel between graphs imports nothing. Commit `feat(wf_create): run the judge and the refiner`.

### Task 5: Refine on the 3D card

**Files:** `addons/wf_create/canvas/cards.py`, `addons/wf_create/operators/generate.py`, tests `test_canvas.py`, `test_generate.py`.

- [x] `refine` BoolProperty (default on); Final Faces drawn only with Refine off; label "Refined with Hi3D/Direct3D", read from `wf_refiner` on the card's newest mesh.
- [x] The operator passes `refine` and sets `obj["wf_refiner"]`. When the refiner fails, the unrefined mesh is kept and the card says why. Commit `feat(wf_create): refine from the 3D card`.

### Task 6: Docs

- [x] `docs/pipeline.md`, `docs/guides/getting-started.md`. Commit `docs(wf_create): describe refinement`.

### Task 7: Real PC

- [x] Install, let the new models download or be reused, generate the 4 test images with Refine on, check the judge's choice, faces, time and that nothing freezes on 12 GB; texture one refined mesh. Report the numbers in the PR.
