---
paths:
  - "addons/*/core/**/*.py"
---

# Rule: Core (pure core)

| | |
|---|---|
| **Where** | `addons/wf_create/core/` |
| **Name** | a domain noun: `scale.py`, `naming.py`, `contract.py` |
| **Test** | `tests/wf_create/test_<module>.py`, no scene. **Required** |

## Responsibility

The add-on's rules: calculations, validation, decisions. Anything that can be expressed with numbers, strings, paths and dataclasses lives here. It is the part that changes most and needs the most tests, so it cannot depend on Blender.

## Required standard

- Standard library only. **Never** `bpy`, `bmesh`, `mathutils`, `gpu`.
- Inputs and outputs are values: `int`, `float`, `str`, `Path`, tuples, `Enum`, `@dataclass(frozen=True)`.
- Pure functions: same arguments, same result; no I/O, no clock, no randomness (if needed, take it as a parameter).
- Validation at the core boundary, with `ValueError` and a message that shows the received value.
- `core/contract.py` declares the marks left on generated meshes (see `anatomy.md`).
- Vectors are `tuple[float, float, float]` behind a type alias (`Vector3`); the service converts to `mathutils` if needed.

## Canonical example

`addons/wf_create/core/scale.py`:

```python
def mesh_scale(mesh_height: float, target: float) -> float:
    if target <= 0:
        raise ValueError(f"Target height must be positive, got {target}.")
    if mesh_height < FLAT_MESH_HEIGHT:
        raise ValueError(f"The mesh is flat, its height is {mesh_height}.")
    return target / mesh_height
```

## Prohibited

- Importing any Blender module or anything from `services/`, `operators/`, `ui/`.
- A class with mutable state when a function would do.
- Messages for the end user (that belongs to the operator).

## Checklist

- [ ] Zero Blender imports
- [ ] Every public function tested on the happy path and on each error
- [ ] Value dataclasses are frozen
