---
paths:
  - "tests/**/*.py"
---

# Rule: Tests

| | |
|---|---|
| **Where** | `tests/wf_<stage>/` for the stage; `tests/test_*.py` for collection-wide policies |
| **Runner** | `pytest` with the `bpy` module from PyPI (ADR 0003) |
| **File name** | `test_<core module>.py` or `test_<operator action>.py` |

## Required standard

- Test name: `test_<unit>_<scenario>_<result>`. E.g. `test_place_landscape_image_scales_display_size_by_aspect`.
- Plain functions, no classes. Arrange/act/assert separated by a **blank line**, no `# Arrange` comments.
- One behavior per test; variations of the same behavior with `@pytest.mark.parametrize`.
- Core tests do not open a scene and do not use Blender fixtures.
- Tests that touch the `.blend` declare `pytestmark = pytest.mark.blender` and use the `scene` fixture (empty factory scene with the stage registered).
- The stage is registered **once per session** (the `addon` fixture in `tests/wf_<stage>/conftest.py`); `unregister` runs at the end and any error in it fails the suite.
- Input files (images, meshes) are **generated inside the test** in `tmp_path` (see `make_image`). Nothing binary in the repository.
- Operators are tested through the front door: `bpy.ops.wf_<stage>.<action>(...)`. Error paths: `pytest.raises(RuntimeError, match=<report message>)` plus an assertion that nothing was created.
- Float comparisons with `pytest.approx`.
- Simple hand-written test doubles; no mocking library for Blender.

## Canonical example

```python
def test_import_image_applies_scene_settings(scene, make_image):
    scene.wf_reference.target_height = 3.0
    scene.wf_reference.opacity = 0.25
    path = make_image("tall", 100, 200)

    bpy.ops.wf_reference.import_image(filepath=str(path))

    reference = bpy.data.objects["REF_tall"]
    assert reference.empty_display_size == pytest.approx(3.0)
    assert reference.location.z == pytest.approx(1.5)
```

## What every stage tests

- Every public function in `core/`: happy path and each error.
- Every operator: result in the `.blend`, scene settings applied, contract on the output, final selection, idempotency when run twice, and every `CANCELLED` path without leftovers.

## Prohibited

- Weakening an assertion, `skip` or `xfail` to get green.
- Tests that depend on the order of other tests.
- Reading files outside `tmp_path` or depending on the machine's Blender configuration.

## Checklist

- [ ] Seen red before green
- [ ] Full `uv run pytest` green
