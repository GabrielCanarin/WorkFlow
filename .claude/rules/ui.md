---
paths:
  - "addons/*/ui/**/*.py"
---

# Rule: UI (panels and menus)

| | |
|---|---|
| **Where** | `addons/wf_<stage>/ui/` |
| **Class** | `WF_<STAGE>_PT_<name>` for panels, `WF_<STAGE>_MT_<name>` for menus |
| **bl_idname** | same as the class name |
| **Test** | not required; registration is covered by the stage tests |

## Responsibility

Showing properties and buttons. The UI is the **view**: it reads state and draws, it never decides or changes anything.

## Required standard

- Every panel in the collection uses `bl_space_type = "VIEW_3D"`, `bl_region_type = "UI"`, `bl_category = "WorkFlow"`, so the user finds every stage in a single tab.
- `bl_label` is the stage name ("Reference", "Retopology"). Subpanels use `bl_parent_id`.
- `layout.use_property_split = True` and `layout.use_property_decorate = False`, matching Blender's native interfaces.
- Operators are referenced through `<Class>.bl_idname`, never a duplicated string.
- A panel's `poll` hides it when it makes no sense (e.g. no object from the previous stage).
- Native Blender icons (`icon="IMAGE_REFERENCE"`); no custom images.
- Context or import/export menu entries are added with `bpy.types.<MENU>.append(func)` in `register` and `remove(func)` in `unregister`.
- Interface text in English (Blender can translate it through `bpy.app.translations` if ever needed).

## Canonical example

`addons/wf_reference/ui/panel.py`.

## Prohibited

- Changing properties, creating datablocks or calling services inside `draw` (it runs on every redraw).
- Heavy loops in `draw` or `poll` (they run several times per second).

## Checklist

- [ ] `WorkFlow` tab, correct prefix
- [ ] `draw` has no side effects
- [ ] Appended menus also removed in `unregister`
