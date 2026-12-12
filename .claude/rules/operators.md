---
paths:
  - "addons/*/operators/**/*.py"
---

# Regra: Operators

| | |
|---|---|
| **Onde** | `addons/wf_<etapa>/operators/<acao>.py`, um operator por arquivo |
| **Classe** | `WF_<ETAPA>_OT_<acao>` (ex.: `WF_REFERENCE_OT_import_image`) |
| **bl_idname** | `wf_<etapa>.<acao>` em `snake_case` (ex.: `wf_reference.import_image`) |
| **Teste** | integração com `pytest.mark.blender`, chamando `bpy.ops.wf_<etapa>.<acao>(...)`. **Obrigatório** |

## Responsabilidade

O operator é o **Command** do Blender: a ação que o usuário dispara por botão, menu, atalho ou busca. Ele é fino: lê o contexto, valida a entrada, chama o núcleo e os services, ajusta seleção e reporta. Mais de ~30 linhas em `execute` é sinal de regra no lugar errado.

## Padrão obrigatório

- `bl_label` curto em Title Case; `bl_description` sempre preenchido (vira tooltip).
- `bl_options = {"REGISTER", "UNDO"}` para todo operator que altera dados. Sem `UNDO` só se não toca no `.blend`.
- `poll` declara quando a ação faz sentido (modo, tipo do objeto ativo). Nunca levante exceção no `poll`.
- `execute` segue sempre a mesma ordem:
  1. ler entrada (propriedades do operator e do `context.scene.wf_<etapa>`);
  2. validar com o `core/` e, se inválido, `self.report({"ERROR"}, ...)` e `return {"CANCELLED"}`;
  3. chamar services, capturando só os erros esperados (`RuntimeError` do Blender) e reportando;
  4. ajustar seleção e objeto ativo;
  5. `self.report({"INFO"}, ...)` e `return {"FINISHED"}`.
- Arquivo do disco: herde `ImportHelper`/`ExportHelper` de `bpy_extras.io_utils` e declare `filter_glob` oculto.
- Propriedades do operator são para ajustes da execução (aparecem no painel Redo). Configuração persistente da etapa mora em `properties.py`.
- Mensagens de `report` em inglês, frase curta, com o dado relevante.
- `operators/__init__.py` expõe a tupla `classes` e `register, unregister = bpy.utils.register_classes_factory(classes)`.

## Exemplo canônico

`addons/wf_reference/operators/import_image.py`.

## Proibições

- Laço sobre vértices, cálculo ou criação de datablock dentro do operator (vai para service/core).
- `bpy.ops` chamando outro operator da própria etapa para reaproveitar lógica: reaproveite o service.
- `print`, `traceback` para o usuário, ou exceção vazando de `execute`.
- `modal` sem forma clara de cancelar (Esc/botão direito) e sem limpar handlers ao sair.

## Checklist

- [ ] `bl_idname`, `bl_label`, `bl_description` e `bl_options` corretos
- [ ] `poll` coerente e testado quando restritivo
- [ ] Caminho de erro retorna `CANCELLED` e não deixa lixo no arquivo (testado)
- [ ] Undo funciona: a ação inteira desfaz com um Ctrl+Z
