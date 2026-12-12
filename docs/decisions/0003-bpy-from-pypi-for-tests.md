# ADR 0003: Tests and builds with bpy from PyPI, pytest and ruff

- **Status:** Accepted
- **Date:** 2026-12-12

## Context

Testing an add-on requires Blender. Running the suite through the executable (`blender --background --python ...`) forces every machine and CI to have Blender installed and makes it awkward to use pytest with the embedded Python. The Blender Foundation publishes `bpy` on PyPI, all of Blender as a module, at the same versions as the releases.

## Decision

- Development environment with `uv`, Python `3.13.*` and the `dev` group in `pyproject.toml`: `bpy==5.2.*`, `pytest>=9.2`, `ruff>=0.17`.
- Tests with pytest, importing `addons/` as packages; integration tests on an empty factory scene.
- Lint and formatting with ruff only.
- `scripts/build.py` uses the extension CLI bundled inside `bpy` to validate and build the zips.

Versions checked on PyPI on 2026-12-12: `bpy` 5.2.5 (5.2 line, requires Python 3.13), `pytest` 9.2.0, `ruff` 0.17.7.

## Alternatives considered

### Running tests inside the Blender executable

- **Pros:** the same binary users run.
- **Cons:** needs Blender installed in CI; pytest must be installed into the embedded Python; slower.
- **Why not:** `bpy` from PyPI covers the same code with less friction.

### `fake-bpy-module` for types and mypy

- **Pros:** autocompletion and static checking.
- **Cons:** installs a fake `bpy` package that conflicts with the real one.
- **Why not:** the tests need the real `bpy`. It can go into a separate environment if type checking becomes a need.

## Consequences

- **Positive:** `uv sync && uv run pytest` on any Linux, Windows or macOS machine; simple CI; builds without Blender installed.
- **Negative:** large `bpy` download; Python pinned to 3.13 while the target is 5.2; the module has no interface, so panel drawing is not visually tested.

## How to revert

Replace `bpy` with a runner that calls the Blender executable and adjust `tests/conftest.py`.
