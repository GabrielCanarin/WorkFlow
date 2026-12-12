---
paths:
  - "addons/*/properties.py"
  - "addons/*/preferences.py"
---

# Regra: Properties e Preferences

| | |
|---|---|
| **Onde** | `addons/wf_<etapa>/properties.py` (configuração por cena) e `preferences.py` (por usuário, se existir) |
| **Classe** | `WF_<ETAPA>_PG_<nome>` para `PropertyGroup`; `WF_<ETAPA>_AP_preferences` para `AddonPreferences` |
| **Registro** | `Scene.wf_<etapa> = PointerProperty(type=...)` |

## Responsabilidade

Declarar tudo que o usuário ajusta. É a "Definition" da etapa: o dado mora aqui, a regra mora no `core/`.

## Padrão obrigatório

- Uma `PointerProperty` por etapa na `Scene`, chamada `wf_<etapa>`. A configuração viaja com o `.blend`.
- Toda propriedade tem `name`, `description`, `default` e limites (`min`, `max`, `soft_max`) quando numérica.
- Use `subtype` e `unit` corretos (`"FACTOR"`, `"DISTANCE"`, `unit="LENGTH"`) para a UI exibir certo.
- Enum: itens gerados a partir de um `Enum` do `core/` (valor estável em `UPPER_SNAKE`), nunca string solta duplicada.
- Preferência que vale para todos os arquivos do usuário (caminho de ferramenta externa, por exemplo) vai em `AddonPreferences` com `bl_idname = __package__`. Só crie quando houver uma.
- Callback `update=` só para refletir mudança visual simples; nunca regra pesada.
- O `register` deste arquivo registra as classes e depois atribui a `PointerProperty`; o `unregister` faz `del` antes de desregistrar.

## Exemplo canônico

`addons/wf_reference/properties.py`.

## Proibições

- Número mágico no operator ou no service que o usuário poderia querer ajustar: vira propriedade.
- Propriedade em `bpy.types.Object` ou `bpy.types.Scene` sem prefixo `wf_<etapa>`.
- Guardar datablock em `StringProperty` com nome: use `PointerProperty(type=bpy.types.Object)`.

## Checklist

- [ ] `description` e limites em toda propriedade
- [ ] Enum ligado ao `Enum` do núcleo
- [ ] `del` da `PointerProperty` no `unregister`
