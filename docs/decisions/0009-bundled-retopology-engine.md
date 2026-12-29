# ADR 0009: Retopology engine compiled from pinned sources and shipped in the zip

- **Status:** Accepted
- **Date:** 2026-12-22

## Context

The next step of the plugin turns a generated mesh into clean quads. Blender's own remeshers do not follow drawn edge flows or a painted quad size. QuadWild Bi-MDF does, is licensed under the GPL 3 like this project, and already proved itself in the maintainer's previous add-on.

It is a set of C++ programs with no official builds that fit: the project needs changes of its own in them, and a regular user cannot compile anything. The original is also slow: it uses one core, and smooths the whole mesh again on every attempt to reach the requested number of quads.

## Decision

- `retopology_engine/sources.toml` pins every source by commit, or by SHA-256 for the one archive. `retopology_engine/patches/` holds the changes, one patch per source. `scripts/build_retopology_engine.py` fetches, patches and compiles them. No binary is committed.
- `.github/workflows/engine.yml` compiles the programs for Windows and Linux x64, tests them on both and hands them to the CI and release workflows, which pack them in the zip under `addons/wf_create/quad_engine/bin/`. The compiled programs are cached until a source, a patch or the script changes.
- Retopology does not depend on the AI engine of ADR 0007. It works on any mesh right after the plugin is installed.
- `runtime/quad_engine.py` runs the programs as separate processes that exchange files in a work folder. A crash or a cancel never takes Blender down.
- A speed change to the engine is accepted when the output files stay identical, byte for byte, to those of the same build without it. The exception is the number of attempts to reach the quad count, which changes the count itself. A fix is accepted when the layouts are as good on real pieces: the original read a variable it never set, so the same input could give two layouts.
- Blossom V and Gurobi, optional parts with licenses that are not free, stay out of the build. The licenses of the sources that go in travel in the zip, next to the programs.

The changes in the patches:

| Patch | What it does |
|---|---|
| `quadwild.patch` | Quad size per patch from a `.sizing` file, surface density from `WF_SURFACE_FACES`, quad count from `WF_TARGET_QUADS`, no smoothing at the end because the add-on fits the quads by itself, `compute_field 0` to skip the directions that the add-on designs by itself, each patch read on its own |
| `xfield_tracer.patch` | Searches the paths of the layout on every core, in a packed graph and without stale entries. Hash tables in place of trees. Smooths the patches on every core. Follows how far every node is from the paths by visiting only the nodes that got closer. Looks for a closed path from both of its ends. Corners are always set before they are read |
| `vcglib.patch` | Limits distance queries to the distance that matters, lets threads share a search grid, tries the cheap checks of the remesh first and measures shared points once, orders the edges of a mesh in linear time, tells most far faces from a packed list of boxes without reading them |
| `comiso.patch` | Builds without an installed BLAS library, and with C++20 on Windows |

Versions checked on 2026-12-22: QuadWild Bi-MDF at `36f5a94` (2026-12-16, latest), and its dependencies at the commits it pins. CoMISo comes from the libigl mirror and OpenMesh 9.0 from the Ubuntu archive, because their own server does not answer from every network.

## Alternatives considered

### Ship the programs compiled for the previous add-on

- **Pros:** nothing to compile.
- **Cons:** Windows only, no speed changes, no way for anyone to check what the binary contains.
- **Why not:** the GPL asks for the sources of what is shipped, and Linux is supported.

### Download the programs when they are first used

- **Pros:** a smaller zip.
- **Cons:** needs the network, a download screen and one more thing that can fail.
- **Why not:** both platforms together add only a few megabytes.

### Do nothing

The plugin keeps handing over dense triangle meshes that cannot be animated.

## Consequences

- **Positive:** one download that works offline; every binary can be rebuilt from this repository; the search for the layout and the smoothing of its patches use the whole processor.
- **Negative:** the project maintains patches on third-party C++; updating a source may mean redoing a patch; the first build after a change takes minutes on CI; there is no build for macOS or ARM.

## How to revert

Remove `retopology_engine/`, its script and workflow, `addons/wf_create/quad_engine/`, `core/quads.py` and `runtime/quad_engine.py`.
