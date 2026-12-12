---
paths:
  - "addons/*/properties.py"
  - "addons/*/preferences.py"
---

# Rule: Properties and Preferences

| | |
|---|---|
| **Where** | `addons/wf_<stage>/properties.py` (per-scene configuration) and `preferences.py` (per user, if it exists) |
| **Class** | `WF_<STAGE>_PG_<name>` for a `PropertyGroup`; `WF_<STAGE>_AP_preferences` for `AddonPreferences` |
| **Registration** | `Scene.wf_<stage> = PointerProperty(type=...)` |

## Responsibility

Declaring everything the user can tweak. It is the stage's data: the data lives here, the rules live in `core/`.

## Required standard

- One `PointerProperty` per stage on `Scene`, named `wf_<stage>`. The configuration travels with the `.blend`.
- Every property has `name`, `description`, `default` and limits (`min`, `max`, `soft_max`) when numeric.
- Use the right `subtype` and `unit` (`"FACTOR"`, `"DISTANCE"`, `unit="LENGTH"`) so the UI displays it correctly.
- Enums: items are generated from an `Enum` in `core/` (stable values in `UPPER_SNAKE`), never loose duplicated strings.
- A preference that applies to all of the user's files (a path to an external tool, for example) goes in `AddonPreferences` with `bl_idname = __package__`. Only create it when one exists.
- `update=` callbacks only to reflect simple visual changes; never heavy rules.
- This file's `register` registers the classes and then assigns the `PointerProperty`; `unregister` runs `del` before unregistering.

## Canonical example

`addons/wf_reference/properties.py`.

## Prohibited

- Magic numbers in the operator or service that the user might want to tweak: they become properties.
- Properties on `bpy.types.Object` or `bpy.types.Scene` without the `wf_<stage>` prefix.
- Storing a datablock as a name in a `StringProperty`: use `PointerProperty(type=bpy.types.Object)`.

## Checklist

- [ ] `description` and limits on every property
- [ ] Enum tied to the core `Enum`
- [ ] `del` of the `PointerProperty` in `unregister`
