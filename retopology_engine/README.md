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

The programs land in `addons/wf_create/quad_engine/bin/<platform>/`, which git ignores, with the licenses of the sources next to them. `scripts/build.py` packs the platforms it finds there; the zips made by CI carry both.

## Change a patch

1. Build once: the patched sources stay in `build/retopology_engine/source/`.
2. Edit them there and run the script again. It keeps the edited sources and compiles only what changed.
3. In the folder of the source, run `git add --intent-to-add .` and write `git diff --ignore-submodules=all` over its patch.
4. Delete `build/retopology_engine/` and build again, to check that the patch applies to clean sources.

## Settings the programs read

| Name | Effect |
|---|---|
| `WF_SURFACE_FACES` | Triangles of the working surface |
| `WF_TARGET_QUADS` | Number of quads to reach, within 2% when it can |
| `WF_BORDER` | File with a line per vertex of the traced surface: its place along its open border and how many quads go all the way around it (0 away from the borders). The layout gets exactly those quads there, and their number overrides `WF_TARGET_QUADS` (ADR 0017) |
| `WF_THREADS` | Number of threads, for comparing results; every core when it is not set |
| `<mesh>.sizing` | File with one size multiplier per triangle, averaged per patch. The add-on does not write it since ADR 0016 |
| `compute_field 0` | Last line of the settings of step 1: leaves the directions out |
