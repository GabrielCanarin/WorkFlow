# Create 3D phase 5a: Parts and Part cards implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** A Parts card wired after an Image card lists the parts to cut out (typed, suggested by the AI or marked with points on one copy of the image) and makes N variations of each part, drawn whole on white; each part lands on its own Part card, whose chosen image feeds a 3D card.

**Pull request:** one PR (tasks 1 to 6), on top of `main` after phase 4.

**Architecture:** Same layers. Graphs, prompts, list parsing and point maths are pure rules in `core/`. The runs live in `runtime/` and `state.py`. Part cards are created and refreshed by a service; operators only read the cards, start the job and hand the result over.

**Spec:** `docs/superpowers/specs/2026-12-13-create-3d-stage-design.md`, section "Phase 5a decisions (parts)".

## Global Constraints

- Everything from the earlier plans still applies: English everywhere, layers, no `bpy` in `core/` or `runtime/`, workers never touch `bpy`, type hints, no comments beyond headers and why-lines.
- Graph nodes must pass `check_graph` against `tests/wf_create/data/object_info.json`, extended with `CheckpointLoaderSimple`, `CLIPTextEncode`, `SAM3_Detect`, `VAEEncode`, `ReferenceLatent`, `ConditioningZeroOut` and `ImageScaleToTotalPixels` captured from the installed engine.
- Values come from the tests on a real Windows PC: SAM3 threshold 0.4, 2 refinement passes for text and none for points; crop 1024 on white with a 15 % margin; Klein 9B + distill LoRA, 4 steps, cfg 1, euler simple, variations as one latent batch.

## Review Focus

- A row with points never sends its name to SAM3, and a row without points never sends points. Owned by Task 2.
- Suggest Parts never deletes a row the user marked or generated. Owned by Task 5.
- Generating again refreshes the same Part card instead of adding a new one. Owned by Task 5.
- Redo of one variation replaces only that image. Owned by Task 5.
- The marking window never changes the source image file. Owned by Task 6.

---

### Task 1: Parts models in the manifest

- [x] Add SAM 3.1 (`Comfy-Org/sam3.1`, `checkpoints/`) and the Klein 9B text encoder `qwen_3_8b_fp8mixed` (`Comfy-Org/Flux-2-Klein-9B`), tier `CORE`, every profile, pinned by revision with size and SHA-256. Move the judge model to every profile.
- [x] Test the targets, profiles and pins in `test_manifest.py`.

### Task 2: Suggest and parts graphs

- [x] `core/parts_graph.py`: `PartSpec`, `PartsRequest` (1 to 8 variations), `suggest_graph`, `parse_parts`, `part_prompt`, `part_slug`, `parts_graph` (one image load, SAM3 and Klein loaded once, one `SaveImage` per part named after the part).
- [x] `core/marking.py`: `to_pixel`, `nearest_point`, `part_color`.
- [x] Tests: engine check, text or points per row, one batch per part, prefixes, request errors, list parsing.

### Task 3: Runs

- [x] `runtime/generation.py`: `run_parts` returns every saved image per part, `run_suggest` returns the parsed names; `output_files` lists every image of a node.
- [x] `state.start_parts`, `state.start_suggest`.
- [x] Tests with the fake engine.

### Task 4: Cards

- [x] `WF_CreateSocketParts`; `WF_CreateNodeParts` (rows with use, name, colour, points, card; variations; Mark on Image; picked row) and `WF_CreateNodePart` (images, chosen); `image_source`, `removes_background` and `wired_image` accept a Part card.
- [x] Shift+A menu on the canvas with Image, Parts, 3D and Texture.

### Task 5: Operators and Part cards

- [x] `services/part_cards.py`: create, wire and stack a Part card per row; refresh it in place.
- [x] Operators: add, remove and pick rows, clear points, choose a variation, Suggest Parts, Generate Parts (all ticked rows or one), Redo (one variation or all).
- [x] Integration tests through `bpy.ops`.

### Task 6: Marking window and real PC check

- [x] `operators/mark_parts.py`: Open Image loads a copy of the image in a new Image Editor window and starts a modal operator that adds, removes and draws coloured points.
- [x] Real Windows PC: Suggest Parts on the witch in 10 s; hat and cloak by name and staff by two points, 2 variations each, in 50 s with a cold engine; a 3D card wired to the hat part made a refined mesh in 69 s.

### Task 7: Rework after the real PC review

The first version cut each part out with SAM3 and redrew the crop; on the real PC the parts drifted from the reference, and point marking was not wanted. Characters need a bare body and a bald head as parts too.

- [x] `core/parts_graph.py`: Klein edits the whole image per part (`ReferenceLatent` on the image, `RepeatLatentBatch` for the variations), BiRefNet and `ImageCropToMask` frame the result on white. Roles by name (body, head, item); item prompts name every other row of the card for removal. `PartsRequest.known` carries the row names. Suggest answers PERSON or OBJECT first; for a person the add-on puts Body, Head and Hair first.
- [x] Remove marking: `core/marking.py`, `operators/mark_parts.py`, the pick and clear operators, point and colour properties, the Mark toggle, and SAM 3.1 from `engine.toml`.
- [x] Tests: whole-image edit, roles and prompts, other rows named, suggest prompt; object info gains `RepeatLatentBatch` and loses `SAM3_Detect` and `CheckpointLoaderSimple`.
- [x] Real Windows PC: witch body, head, hair, dress and hat in 67 s cold; witch boots, hair and dress, car wheel and lantern glass with 2 variations in 108 s.

### Task 8: Qwen Image Edit and the prompt-and-review loop

The Klein redraws lost the style, left skin on clothes and broke the T-pose. A rewrite learned from the AZE flow and its mistakes.

- [x] Qwen Image Edit 2511 (int8) + Lightning 4 steps, the Qwen 2.5 VL text encoder and VAE in `engine.toml`; Klein, `RepeatLatentBatch` and `CLIPTextEncode` dropped from the parts graphs.
- [x] `runtime/part_agent.py`: the loop per part as a generator (list what to erase, confirm each item is not a piece of the part, draw with "erase everything but", judge with a closed menu by 3x3 zoom, fixed fix per problem); body, head and hair from one chain; `run_tasks` batches every part's drawings into one graph and every question into another. `runtime/parts.py` runs the batches on the engine.
- [x] `core/part_prompts.py`: prompts per role, subject and list parsing (`parse_subject`, `parse_items`, `parse_suggestion` with three kinds: person, creature, object).
- [x] Body, head and hair at 1024, items at 768; the bar moves per batch.
- [x] Real Windows PC: witch, knight, fox, car and lantern; witch 7 parts from 300 s to about 155 to 270 s.

### Task 9: Refiner fixes found while testing the parts in 3D

- [x] Direct3D at 20 steps; `services/mesh_data.tunnels` and `core/refine.tore`: a refined mesh that tore is replaced by the unrefined one, with a warning on the card.
- [x] Hi3D refines the 512 Pixal3D mesh rebuilt as an open surface (`RemeshMesh` udf), both refiners close their result as a solid and decimate to the cap, and Pixal3D is back on the template's 12 / 20 / 12 steps. Dress: 43 to 49 s, no plate and no visible holes, against 190 s for the AZE flow.

### Task 10: Cut each part out of the picture and complete it

Drawn from the whole picture, a part drifted from the reference: other colors, another angle, a glove with its sleeve and fingers. Compared on the real PC against a faded-context edit, Klein 9B, three try-off LoRAs and an 8 step LoRA, the locked cut-out kept the part's own pixels and won on six characters, a car and a lantern.

- [x] `core/cut_graph.py`: `locate_graph` asks SAM 3.1 for every row by name on the framed subject (the best copy and, with `name:8`, every copy); `cut_graph` crops a close-up from a frame twice as sharp, asks SAM again there, takes off the smaller parts in front and the skin, and pastes the part on white.
- [x] `core/masks.py` reads the engine's mask PNGs with the standard library; `core/cutout.py` decides from them whether a part was found, which outline to trust and where the editor may draw: close to the part, or anywhere when most of it is hidden (a shield behind a body) or it is hair.
- [x] `core/parts_graph.py`: the frame graph saves a 2048 copy for close-ups; an edit with a lock starts from image 1 and `SetLatentNoiseMask` keeps what the lock picture leaves black.
- [x] `runtime/part_agent.py`: items and hair that SAM finds are completed from their cut-out, once, and judged only on what the editor may have added; a row SAM misses is drawn from the picture as before, and its judge also asks whether the part is in the drawing at all, which outweighs every other problem (a cleanup that wiped a thin bracelet left a blank picture with nothing to fault, and it won). An object's part named as one thing that SAM finds in pieces close to its best copy, smaller together, is cut whole (an axe's handle crosses its head); a part named as a pair is kept to one after cutting too (SAM's best copy of "ears" held both); a piece of a cut-out apart from its biggest piece and under half as bright is in the shadow of what hid the rest, so it is covered in white and the editor draws there again (the root of a fox's tail between her legs came out as a dark flap); a body and a head are not asked about rows that name anatomy every body has, such as ears, because erasing them alone took the head. An object's body keeps its own pixels and only the places the pieces SAM marked leave are drawn, once; it is asked only about a piece SAM missed. A person's body is a plain toy-like base; a skin color no person is born with is named by the vision model, because the editor does not read it from the picture.
- [x] SAM 3.1 is back in `engine.toml`; object info regains its nodes.
- [x] Real Windows PC: boy with a mask and floor-length hair, hair and mask with the picture's own pixels; finding and cutting the parts takes about 8 s.
- [x] Real Windows PC, six characters, a car and a lantern through the card: a part SAM counts among another part's copies (a face mask as a second bandana) loses only that part's best copy; a car's body asked about every piece was drawn twelve times and lost its hood, so marked pieces are no longer asked about; a green ninja's body came back pink until the prompt named the color.
- [x] Second pass on the same eight pictures: a named human tone overdid it ("pale pink" turned a pale boy bubblegum pink), so only unusual colors are named; a part that is mostly hidden is asked for its shape, because the editor drew a round shield behind a knight as a teardrop; a close-up of the framed subject (the head, a part SAM misses) is cut from the 2048 frame.
