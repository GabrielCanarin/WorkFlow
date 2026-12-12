# ADR 0002: core, services, operators and ui layers

- **Status:** Accepted
- **Date:** 2026-12-12

## Context

Blender add-ons often pile everything into an operator's `execute`: reading the context, computing, changing data and messaging. That prevents testing without Blender, depends on the interface context and scatters rules across UI files.

## Decision

Every stage follows `ui → operators → services → core`, with `properties.py` for configuration:

- `core/`: plain Python, no `bpy`.
- `services/`: Blender data API, no `bpy.context` and no `bpy.ops`.
- `operators/`: one operator per file, thin.
- `ui/`: drawing only.

Detailed rules in `.claude/rules/` and the living example in `addons/wf_reference/`.

## Alternatives considered

### Flat structure (`operators.py`, `panels.py`, `utils.py`)

- **Pros:** common in tutorials, fewer folders.
- **Cons:** `utils.py` becomes a dumping ground; nothing stops `bpy.context` from appearing anywhere.
- **Why not:** it does not scale to stages with real geometry and rules.

### Full Clean Architecture with interfaces and injection

- **Pros:** maximum isolation.
- **Cons:** abstractions without a second use; Blender already is the only infrastructure.
- **Why not:** speculative complexity.

## Consequences

- **Positive:** rules testable in milliseconds; short, predictable operators; the AI knows where each piece of code lives.
- **Negative:** more files per stage; requires discipline in review (`architecture-guard` agent).

## How to revert

Move each layer's content into the files that use it and delete the matching rules.
