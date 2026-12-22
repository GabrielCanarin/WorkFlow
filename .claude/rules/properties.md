---
paths:
  - "addons/*/properties.py"
  - "addons/*/preferences.py"
---

# Rule: Properties and Preferences

| | |
|---|---|
| **Where** | on the cards in `canvas/cards.py` (saved in the `.blend`), `properties.py` (this session only) and `preferences.py` (per user) |
| **Class** | `WF_CREATE_PG_<name>` for a `PropertyGroup`; `WF_CREATE_AP_preferences` for `AddonPreferences` |
| **Registration** | `WindowManager.wf_create = PointerProperty(type=...)` |

## Responsibility

Declaring everything the user can tweak. It is the add-on's data: the data lives here, the rules live in `core/`.

## Required standard

- What the user sets for a card is a property of that card, so it travels with the canvas in the `.blend`. What only describes this machine (the GPU, the engine) lives on the `WindowManager` and is never saved.
- Every property has `name`, `description`, `default` and limits (`min`, `max`, `soft_max`) when numeric.
- Use the right `subtype` and `unit` (`"FACTOR"`, `"DISTANCE"`, `unit="LENGTH"`) so the UI displays it correctly.
- Enums: items are generated from an `Enum` in `core/` (stable values in `UPPER_SNAKE`), never loose duplicated strings.
- A preference that applies to all of the user's files (a path to an external tool, for example) goes in `AddonPreferences` with `bl_idname = __package__`.
- `update=` callbacks only to reflect simple visual changes; never heavy rules.
- This file's `register` registers the classes and then assigns the `PointerProperty`; `unregister` runs `del` before unregistering.

## Canonical example

`addons/wf_create/properties.py`.

## Prohibited

- Magic numbers in the operator or service that the user might want to tweak: they become properties.
- Properties on Blender types without the `wf_create` prefix.
- Storing a datablock as a name in a `StringProperty`: use `PointerProperty(type=bpy.types.Object)`.

## Checklist

- [ ] `description` and limits on every property
- [ ] Enum tied to the core `Enum`
- [ ] `del` of the `PointerProperty` in `unregister`
