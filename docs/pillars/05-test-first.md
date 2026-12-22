# Pillar 5: Test-first in two layers

## Problem

An add-on tested only by clicking through the interface breaks silently with every Blender release and every refactor. And a test that needs the whole Blender application is too slow to run all the time.

## Rule

No production code without a test that failed first. Tests come in two layers:

| Layer | Target | How it runs | Speed |
|---|---|---|---|
| Core | `core/` | pytest, no scene | milliseconds |
| Integration | `services/` + `operators/` | pytest with `bpy` from PyPI, empty factory scene | tenths of a second |

The AI engine is never needed: `tests/wf_create/fake_comfy.py` answers in its place, so the whole flow runs in CI without a GPU.

## How to apply

- Cycle: red test → minimal implementation → green → refactor (`/tdd`).
- Operators are tested through the front door (`bpy.ops.wf_create.<action>`), including error paths.
- Inputs are generated inside the test (`tests/wf_create/png_files.py`).
- CI runs lint and the full suite on every PR (`.github/workflows/ci.yml`).

## Example in the repository

`tests/wf_create/test_scale.py` covers the core; `tests/wf_create/test_generate.py` covers the operator from the button to the mesh, including a missing image, a cancel and an engine failure.

## Common mistakes

- Writing the test afterwards and watching it pass on the first run (it proves nothing).
- Testing `core/` with a scene open.
- `skip` "to sort it out later".
