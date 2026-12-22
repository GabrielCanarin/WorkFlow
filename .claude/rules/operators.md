---
paths:
  - "addons/*/operators/**/*.py"
---

# Rule: Operators

| | |
|---|---|
| **Where** | `addons/wf_create/operators/<action>.py`, one operator per file |
| **Class** | `WF_CREATE_OT_<action>` (e.g. `WF_CREATE_OT_load_image`) |
| **bl_idname** | `wf_create.<action>` in `snake_case` (e.g. `wf_create.load_image`) |
| **Test** | integration with `pytest.mark.blender`, calling `bpy.ops.wf_create.<action>(...)`. **Required** |

## Responsibility

An operator is Blender's **Command**: the action the user triggers from a button, menu, shortcut or search. It is thin: it reads the context, validates input, calls the core and services, adjusts the selection and reports. More than ~30 lines in `execute` is a sign that rules are in the wrong place.

## Required standard

- Short `bl_label` in Title Case; `bl_description` always filled in (it becomes the tooltip).
- `bl_options = {"REGISTER", "UNDO"}` for every operator that changes data. Leave out `UNDO` only if it does not touch the `.blend`.
- `poll` states when the action makes sense (mode, type of the active object). Never raise in `poll`.
- `execute` always follows the same order:
  1. read input (operator properties, the card and `context.window_manager.wf_create`);
  2. validate with `core/`; if invalid, `self.report({"ERROR"}, ...)` and `return {"CANCELLED"}`;
  3. call services, catching only the expected errors (Blender's `RuntimeError`) and reporting them;
  4. adjust selection and the active object;
  5. `self.report({"INFO"}, ...)` and `return {"FINISHED"}`.
- Files on disk: inherit `ImportHelper`/`ExportHelper` from `bpy_extras.io_utils` and declare a hidden `filter_glob`.
- Operator properties are per-execution tweaks (they show in the Redo panel). What the user sets and keeps lives on the cards (`canvas/cards.py`).
- `report` messages are short English sentences that include the relevant data.
- `operators/__init__.py` exposes the `classes` tuple and `register, unregister = bpy.utils.register_classes_factory(classes)`.

## Canonical example

`addons/wf_create/operators/load_image.py`.

## Prohibited

- Loops over vertices, calculations or datablock creation inside the operator (they go to service/core).
- Calling another operator of the add-on through `bpy.ops` to reuse logic: reuse the service.
- `print`, tracebacks shown to the user, or exceptions leaking out of `execute`.
- A `modal` operator without a clear way to cancel (Esc/right click) and without cleaning up handlers on exit.

## Checklist

- [ ] Correct `bl_idname`, `bl_label`, `bl_description` and `bl_options`
- [ ] Sensible `poll`, tested when restrictive
- [ ] Error paths return `CANCELLED` and leave no garbage in the file (tested)
- [ ] Undo works: the whole action is undone with one Ctrl+Z
