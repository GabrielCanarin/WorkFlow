# Design patterns

The patterns below are the ones Blender itself imposes or that solve a real problem in this repository. Any pattern outside this list needs a concrete problem it solves and, if it changes the structure, an ADR.

| Pattern | Where it appears | Problem it solves |
|---|---|---|
| Command | `operators/` | A user action with undo, redo, shortcut and search. Each operator is a command with `poll` (can it run?) and `execute` (run it). |
| Adapter | `services/` | Turns datablocks into values for `core/` and applies the result back. The core never sees Blender. |
| Value Object | `core/` (`PixelSize`, `Placement`) | Immutable data, validated on creation, compared by value. Tests stay simple and side-effect free. |
| Strategy | `core/` with an `Enum` plus a table or functions (`_ROTATIONS[view]`) | Variations of the same calculation (front, side, top view; export format) without chained `if`s. |
| Registry | `classes` + `register_classes_factory` | Symmetric registration and unregistration of everything the stage exposes. |
| Observer (Blender's) | `update=` on properties, `bpy.app.handlers`, `msgbus` | Reacting to changes. Use sparingly: every registered observer must be removed in `unregister`. |
| Pipeline / data contract | `docs/pipeline.md`, `core/contract.py` | Independent stages that chain together without knowing each other. |

## Principles above the patterns

- **SOLID in moderation**: one responsibility per function and per file; dependencies come in as parameters.
- **YAGNI**: no base class, factory or interface before the second concrete use.
- **DRY without excess**: duplicating three lines between stages beats coupling stages.
- **Composition over inheritance**: only inherit from Blender classes (`Operator`, `Panel`, `PropertyGroup`) and `bpy_extras` helpers.
- **Early returns** instead of nested `if`s; expected errors are specific exceptions.

## What not to use

| Avoid | Why | Do this instead |
|---|---|---|
| Singletons or stateful modules | Undo, reloading the file and disabling the extension leave the state invalid | State in the `.blend` (properties) or local to the function |
| A generic "BaseOperator" class | Hides `bl_options` and `poll`, makes an operator hard to read on its own | Explicit, short operators; shared logic goes to a service |
| A service that calls `bpy.ops` | Depends on context, area and mode; slow in loops | The data API and `bmesh` |
| A Repository/ORM over `bpy.data` | `bpy.data` already is the repository | Service functions named after the domain |
