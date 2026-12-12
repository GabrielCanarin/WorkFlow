# Running tests

## Commands

```bash
uv run pytest                                   # everything
uv run pytest tests/wf_reference -q             # one stage
uv run pytest -m "not blender"                  # core and policies only
uv run pytest -k landscape                      # by name
uv run ruff check . && uv run ruff format --check .
```

## How it works

- `pyproject.toml` puts `addons/` on the import path, so tests import `wf_reference` as a package.
- `bpy` from PyPI is all of Blender as a Python module, at the same version as the minimum target (5.2).
- `tests/conftest.py` provides `clean_scene`: it loads factory settings with an empty scene before each integration test.
- `tests/wf_<stage>/conftest.py` registers the stage once per session and provides `scene` and input generators.

## Common problems

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: bpy` | Environment not created | `uv sync` |
| `uv` complains about the Python version | `bpy` 5.2 requires Python 3.13 | `uv python install 3.13` |
| A test passes alone and fails in the suite | State leaking between tests | Use the `scene` fixture; do not keep datablocks in globals |
| Unexpected `RuntimeError` from `bpy.ops` | The operator reported `ERROR` | Read the message; it is the `self.report` text |
