---
paths:
  - "addons/*/core/**/*.py"
---

# Rule: Core (pure core)

| | |
|---|---|
| **Where** | `addons/wf_<stage>/core/` |
| **Name** | a domain noun: `framing.py`, `images.py`, `contract.py` |
| **Test** | `tests/wf_<stage>/test_<module>.py`, no scene. **Required** |

## Responsibility

The stage's rules: calculations, validation, decisions. Anything that can be expressed with numbers, strings, paths and dataclasses lives here. It is the part that changes most and needs the most tests, so it cannot depend on Blender.

## Required standard

- Standard library only. **Never** `bpy`, `bmesh`, `mathutils`, `gpu`.
- Inputs and outputs are values: `int`, `float`, `str`, `Path`, tuples, `Enum`, `@dataclass(frozen=True)`.
- Pure functions: same arguments, same result; no I/O, no clock, no randomness (if needed, take it as a parameter).
- Validation at the core boundary, with `ValueError` and a message that shows the received value.
- `core/contract.py` exists in every stage and declares the keys of the contract between stages (see `stages.md`).
- Vectors are `tuple[float, float, float]` behind a type alias (`Vector3`); the service converts to `mathutils` if needed.

## Canonical example

`addons/wf_reference/core/framing.py`:

```python
def place(pixels: PixelSize, target_height: float, view: View) -> Placement:
    if target_height <= 0:
        raise ValueError(f"Target height must be positive, got {target_height}.")

    display_size = target_height * max(1.0, pixels.aspect)
    lift = 0.0 if view is View.TOP else target_height / 2
    return Placement(
        display_size=display_size,
        location=(0.0, 0.0, lift),
        rotation=_ROTATIONS[view],
    )
```

## Prohibited

- Importing any Blender module or anything from `services/`, `operators/`, `ui/`.
- A class with mutable state when a function would do.
- Messages for the end user (that belongs to the operator).

## Checklist

- [ ] Zero Blender imports
- [ ] Every public function tested on the happy path and on each error
- [ ] Value dataclasses are frozen
