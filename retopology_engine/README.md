# Retopology engine

Pinned sources and patches of the two programs the add-on runs to turn triangles into quads. The reasons are in `docs/decisions/0009-bundled-retopology-engine.md`.

| Path | Purpose |
|---|---|
| `sources.toml` | Every source with its commit or SHA-256, and its folder in the build tree |
| `patches/` | The changes made for this project, one patch per source |

## Build

Needs git, CMake, Ninja and a C++20 compiler. On Windows, run it from a Visual Studio developer prompt.

```bash
uv run python scripts/build_retopology_engine.py
```

The programs land in `addons/wf_create/quad_engine/bin/<platform>/`, which git ignores.

## Change a patch

1. Build once: the patched sources stay in `build/retopology_engine/source/`.
2. Edit them there and run the script again. It keeps the edited sources and compiles only what changed.
3. In the folder of the source, run `git add --intent-to-add .` and write `git diff --ignore-submodules=all` over its patch.
4. Delete `build/retopology_engine/` and build again, to check that the patch applies to clean sources.
