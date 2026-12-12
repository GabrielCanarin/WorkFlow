# Pillar 2: Pure core, thin edges

## Problem

Logic written directly in an operator's `execute` can only be tested by opening Blender, depends on the context and mixes decisions with effects. It becomes hard to tell what the stage decides and what it merely applies.

## Rule

Rules live in `core/`, in plain Python with no Blender imports. Everything else is an edge: `services/` apply the rules to datablocks, `operators/` connect the user to the flow and `ui/` only draws.

## How to apply

- Ask: "can this be computed from numbers, strings and paths alone?" If so, it belongs in `core/`.
- Core inputs and outputs are values (`dataclass(frozen=True)`, `Enum`, tuples).
- The service turns a datablock into a value (`pixel_size(image)`) and applies the value back (`create_reference(..., placement, ...)`).
- The operator does not compute: it reads, calls, selects and reports.

## Example in the repository

`addons/wf_reference/core/framing.py` decides size, position and rotation; `addons/wf_reference/services/reference.py` only copies those values onto the empty.

## Common mistakes

- `import mathutils` in `core/` "just to use Vector".
- Aspect ratio math inside the operator.
- `core/` reading files from disk.
