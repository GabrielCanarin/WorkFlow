# Pillar 2: Pure core, thin edges

## Problem

Logic written directly in an operator's `execute` can only be tested by opening Blender, depends on the context and mixes decisions with effects. It becomes hard to tell what the add-on decides and what it merely applies.

## Rule

Rules live in `core/`, in plain Python with no Blender imports. Everything else is an edge: `services/` apply the rules to datablocks, `operators/` connect the user to the flow and `ui/` only draws.

## How to apply

- Ask: "can this be computed from numbers, strings and paths alone?" If so, it belongs in `core/`.
- Core inputs and outputs are values (`dataclass(frozen=True)`, `Enum`, tuples).
- The service turns a datablock into a value (the height of an imported mesh) and applies the value back (the scale).
- The operator does not compute: it reads, calls, selects and reports.

## Example in the repository

`addons/wf_create/core/scale.py` decides the scale that brings a mesh to the typed height; `addons/wf_create/services/importer.py` only applies it to the mesh.

## Common mistakes

- `import mathutils` in `core/` "just to use Vector".
- Scale math inside the operator.
- `core/` reading files from disk.
