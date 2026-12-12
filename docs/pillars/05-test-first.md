# Pillar 5: Test-first in two layers

## Problem

An add-on tested only by clicking through the interface breaks silently with every Blender release and every refactor. And a test that needs the whole Blender application is too slow to run all the time.

## Rule

No production code without a test that failed first. Tests come in two layers:

| Layer | Target | How it runs | Speed |
|---|---|---|---|
| Core | `core/` | pytest, no scene | milliseconds |
| Integration | `services/` + `operators/` | pytest with `bpy` from PyPI, empty factory scene | tenths of a second |

Collection-wide policies (`tests/test_manifests.py`, `tests/test_contract.py`) run alongside and automatically apply to every new stage.

## How to apply

- Cycle: red test → minimal implementation → green → refactor (`/tdd`).
- Operators are tested through the front door (`bpy.ops.wf_<stage>.<action>`), including error paths.
- Inputs are generated inside the test (`make_image` in `tests/wf_reference/conftest.py`).
- CI runs lint and the full suite on every PR (`.github/workflows/ci.yml`).

## Example in the repository

`tests/wf_reference/test_framing.py` covers the core; `tests/wf_reference/test_import_image.py` covers the operator, including a missing file and an unsupported extension.

## Common mistakes

- Writing the test afterwards and watching it pass on the first run (it proves nothing).
- Testing `core/` with a scene open.
- `skip` "to sort it out later".
