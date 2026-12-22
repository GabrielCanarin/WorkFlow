---
paths:
  - "tests/**/*.py"
---

# Rule: Tests

| | |
|---|---|
| **Where** | `tests/wf_create/` for the add-on; `tests/test_*.py` for the manifest and the READMEs |
| **Runner** | `pytest` with the `bpy` module from PyPI (ADR 0003) |
| **File name** | `test_<core module>.py` or `test_<operator action>.py` |

## Required standard

- Test name: `test_<unit>_<scenario>_<result>`. E.g. `test_check_disk_smaller_than_the_install_is_below_minimum`.
- Plain functions, no classes. Arrange/act/assert separated by a **blank line**, no `# Arrange` comments.
- One behavior per test; variations of the same behavior with `@pytest.mark.parametrize`.
- Core tests do not open a scene and do not use Blender fixtures.
- Tests that touch the `.blend` declare `pytestmark = pytest.mark.blender` and use the `clean_scene` fixture (empty factory scene) or `registered` (the add-on registered, and unregistered at the end).
- No test reaches the network or a GPU: `fake_comfy` stands in for the engine and `file_server` for the downloads.
- Input files (images, meshes) are **generated inside the test** in `tmp_path` (see `tests/wf_create/png_files.py`). Nothing binary in the repository.
- Operators are tested through the front door: `bpy.ops.wf_create.<action>(...)`. Error paths: `pytest.raises(RuntimeError, match=<report message>)` plus an assertion that nothing was created.
- Float comparisons with `pytest.approx`.
- Simple hand-written test doubles; no mocking library for Blender.

## Canonical example

```python
def test_check_uses_the_gpu_with_the_most_memory():
    gpus = (Gpu("Small", 4 * GIB, "500.0"), Gpu("Big", 24 * GIB, "581.15"))

    findings = check(replace(good_machine(), gpus=gpus))

    assert findings[0].found == "Big, 24 GB"
    assert findings[1].level is Level.OK
```

## What is always tested

- Every public function in `core/`: happy path and each error.
- Every operator: result in the `.blend`, card settings applied, marks on the output, idempotency when run twice, and every `CANCELLED` path without leftovers.

## The retopology engine

Tests that run the compiled programs carry `needs_engine` (`tests/wf_create/test_quad_engine.py`). They are skipped on a machine that never built the engine and always run on CI, which sets `WF_REQUIRE_QUAD_ENGINE`.

## Prohibited

- Weakening an assertion, `skip` or `xfail` to get green (the exceptions are the engine above and a test of something only one operating system has).
- Tests that depend on the order of other tests.
- Reading files outside `tmp_path` or depending on the machine's Blender configuration.

## Checklist

- [ ] Seen red before green
- [ ] Full `uv run pytest` green
