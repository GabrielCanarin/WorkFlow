---
paths:
  - "addons/*/__init__.py"
  - "addons/*/*/__init__.py"
---

# Rule: Registration (`__init__.py`)

## Required standard

The add-on's root `__init__.py` only registers. No classes, properties or logic in it.

```python
from . import operators, properties, ui

_modules = (properties, operators, ui)


def register() -> None:
    for module in _modules:
        module.register()


def unregister() -> None:
    for module in reversed(_modules):
        module.unregister()
```

- Order: `properties` → `operators` → `ui` (whatever is used registers before whatever uses it). `unregister` runs in reverse order.
- Each subpackage with Blender classes exposes `classes` and uses `bpy.utils.register_classes_factory(classes)`.
- `core/__init__.py` and `services/__init__.py` stay empty.
- Extensions do not use `bl_info`: identity and version live only in `blender_manifest.toml`.
- Everything `register` creates, `unregister` undoes: classes, `PointerProperty`, appended menus, keymaps, handlers, timers, `msgbus`.
- Keymaps: create them in `wm.keyconfigs.addon`, keep the `(keymap, item)` pairs in a module-level list and remove them in `unregister` (the only module state allowed).

## Prohibited

- Manual reloads with `importlib.reload` (Blender handles that for extensions).
- Running logic at module import time (creating datablocks, reading files).

## Checklist

- [ ] Enable, disable and enable again works without errors (the session test covers it)
- [ ] Nothing is left registered after `unregister`
