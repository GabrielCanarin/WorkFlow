---
paths:
  - "addons/*/ui/**/*.py"
---

# Regra: UI (painéis e menus)

| | |
|---|---|
| **Onde** | `addons/wf_<etapa>/ui/` |
| **Classe** | `WF_<ETAPA>_PT_<nome>` para painel, `WF_<ETAPA>_MT_<nome>` para menu |
| **bl_idname** | igual ao nome da classe |
| **Teste** | não obrigatório; o registro é coberto pelo teste da etapa |

## Responsabilidade

Mostrar propriedades e botões. A UI é **view**: lê estado e desenha, nunca decide nem altera.

## Padrão obrigatório

- Todo painel da coleção fica em `bl_space_type = "VIEW_3D"`, `bl_region_type = "UI"`, `bl_category = "WorkFlow"`, para o usuário achar todas as etapas numa aba só.
- `bl_label` é o nome da etapa ("Reference", "Retopology"). Subpainel usa `bl_parent_id`.
- `layout.use_property_split = True` e `layout.use_property_decorate = False`, padrão das interfaces nativas do Blender.
- Operador referenciado por `<Classe>.bl_idname`, nunca string duplicada.
- `poll` do painel esconde o painel quando não faz sentido (ex.: nenhum objeto da etapa anterior).
- Ícones nativos do Blender (`icon="IMAGE_REFERENCE"`); sem imagens próprias.
- Menu de contexto ou de import/export entra com `bpy.types.<MENU>.append(func)` no `register` e `remove(func)` no `unregister`.

## Exemplo canônico

`addons/wf_reference/ui/panel.py`.

## Proibições

- Alterar propriedade, criar datablock ou chamar service dentro de `draw` (roda a cada redesenho).
- Laço pesado em `draw` ou `poll` (eles rodam várias vezes por segundo).
- Texto de interface em português (o Blender traduz via `bpy.app.translations` se um dia for preciso).

## Checklist

- [ ] Aba `WorkFlow`, prefixo correto
- [ ] `draw` sem efeito colateral
- [ ] Menus anexados também removidos no `unregister`
