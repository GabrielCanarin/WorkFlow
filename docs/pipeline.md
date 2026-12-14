# Pipeline and contract between stages

The goal of the collection is to take an **image** to an **engine-ready asset**. Each stage is an independent extension; users install only the ones they need.

## Stages

| # | Extension | Receives | Delivers | Status |
|---|---|---|---|---|
| 1 | `wf_reference` | Image file | Sized image empty in the `WF Reference` collection | Implemented |
| 2 | `wf_create` | Image file | Textured 3D model | Phase 4: canvas, image to mesh at real scale, automatic refinement (Hi3D or Direct3D), Texture card (color, metal, roughness, AO) |
| 3 | Cleanup and retopology | Base mesh | Optimized mesh | Planned |
| 4 | UV and textures | Optimized mesh | Mesh with UVs and materials | Planned |
| 5 | Export | Final mesh | File for the engine | Planned (engine to be defined) |

Names, order and deliverables of stages 2 to 5 are the initial plan and may change. When a stage is implemented, update this table with its `wf_<stage>` id and status.

## Contract

Stages do not import each other. They meet inside the `.blend` through these rules:

| Rule | Value | Where it lives in the code |
|---|---|---|
| Stage mark on every object produced | `obj["wf_stage"] = "<stage>"` | `core/contract.py` → `STAGE_KEY`, `STAGE` |
| Source image, when there is one | `obj["wf_source_image"] = <path>` | `core/contract.py` → `SOURCE_IMAGE_KEY` |
| Output collection | `WF <Stage>` (e.g. `WF Reference`); stage 2 uses `High Poly`, see below | `core/contract.py` → `COLLECTION_NAME` |

How a stage finds its input:

1. It looks for objects whose `wf_stage` matches the previous stage.
2. If the user has objects selected, it uses the selection filtered by the mark; otherwise, every marked object.
3. It never relies on object names, which the user may change.

A stage **may** accept unmarked objects (a hand-made model, for example), as long as it treats that as valid input and tests the case.

Stage 2 (`wf_create`) is the one exception to the collection name: its output collection is `High Poly`, because its meshes are the high-poly source for the later stages. Later stages find those meshes through `wf_stage == "create"`, never through the collection name. Files that already have a `WF Create` collection keep it untouched; new meshes go to `High Poly`.

Stage 2 also marks each generated mesh with `obj["wf_card"]` (the canvas card that made it) and, when it was refined, `obj["wf_refiner"]` (`hi3d` or `direct3d`). These keys are local to `wf_create` and later stages must not depend on them.

## Changing the contract

A new key or a different value breaks anyone already using the file. It requires:

1. An ADR in `docs/decisions/`.
2. Updating this page and `tests/test_contract.py`.
3. A major `version` bump in every affected stage.
