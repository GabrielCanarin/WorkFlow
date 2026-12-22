# ADR 0001: One Blender extension per stage

- **Status:** Superseded by ADR-0008
- **Date:** 2026-12-12

## Context

WorkFlow. takes an image to an engine-ready asset through several stages (reference, modeling, retopology, UV and textures, export). Users may want only part of the process, and each stage evolves at its own pace.

## Decision

Each stage is a separate Blender extension in `addons/wf_<stage>/`, with its own `blender_manifest.toml`, version and tests. Stages do not import each other; they chain through a data contract in the `.blend` (`docs/pipeline.md`).

## Alternatives considered

### A single add-on with one module per stage

- **Pros:** easy code sharing, one install.
- **Cons:** installs everything to use one part; a change in one stage requires a new version of all of them; coupling grows unnoticed.
- **Why not:** it contradicts the "one plugin per stage" goal.

### Separate extensions plus a common package imported by all

- **Pros:** no duplication.
- **Cons:** Blender extensions are isolated (`bl_ext.<repo>.<id>`) and must be self-contained; a common package becomes an install and version dependency across all of them.
- **Why not:** high cost for little repeated code. Can be revisited if duplication grows.

## Consequences

- **Positive:** stages install and version on their own; failures stay isolated; tests per stage.
- **Negative:** small duplications (e.g. `core/contract.py` in every stage), mitigated by `tests/test_contract.py`.

## How to revert

Merge the folders into one package with a subpackage per stage and a single manifest.
