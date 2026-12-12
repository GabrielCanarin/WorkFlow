---
paths:
  - "addons/*/__init__.py"
  - "addons/*/*/__init__.py"
---

# Regra: Registro (`__init__.py`)

## Padrão obrigatório

O `__init__.py` raiz do add-on só registra. Nada de classe, propriedade ou lógica nele.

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

- Ordem: `properties` → `operators` → `ui` (quem é usado registra antes de quem usa). `unregister` na ordem inversa.
- Cada subpacote com classes Blender expõe `classes` e usa `bpy.utils.register_classes_factory(classes)`.
- `core/__init__.py` e `services/__init__.py` ficam vazios.
- Extensão não usa `bl_info`: identidade e versão ficam só no `blender_manifest.toml`.
- Tudo que o `register` cria, o `unregister` desfaz: classes, `PointerProperty`, menus anexados, atalhos (`keymaps`), handlers, timers, `msgbus`.
- Atalhos: crie em `wm.keyconfigs.addon`, guarde os pares `(keymap, item)` numa lista do módulo e remova no `unregister` (é o único estado de módulo permitido).

## Proibições

- Reload manual com `importlib.reload` (o Blender cuida disso nas extensões).
- Executar lógica no import do módulo (criar datablock, ler arquivo).

## Checklist

- [ ] Habilitar, desabilitar e habilitar de novo funciona sem erro (o teste de sessão cobre)
- [ ] Nada sobra registrado depois do `unregister`
