# Pilar 6: Respeito ao arquivo do usuário

## Problema

O `.blend` é o trabalho do usuário. Um add-on que apaga, renomeia ou altera o que não devia, que não desfaz com Ctrl+Z, que deixa lixo registrado ao ser desabilitado ou que trava em malha grande perde a confiança de quem usa.

## Regra

Toda ação é desfazível, não destrutiva, idempotente, limpa no registro e rápida em escala.

## Como aplicar

- **Undo**: operator que altera dados tem `bl_options = {"REGISTER", "UNDO"}`; a ação inteira desfaz em um passo.
- **Não destrutivo**: a etapa cria seus próprios objetos e coleções; não apaga nem sobrescreve o que não criou. Quando transformar uma malha, prefira gerar uma nova ou trabalhar numa cópia marcada.
- **Idempotente**: `ensure_*` reaproveita o que existe; rodar duas vezes não duplica coleção nem imagem.
- **Erro sem lixo**: caminho de `CANCELLED` não deixa datablock pela metade.
- **Registro limpo**: tudo que o `register` cria, o `unregister` remove.
- **Escala**: API em massa (`foreach_get`, `numpy`, `bmesh`), nunca `bpy.ops` em laço (`.claude/rules/performance.md`).
- **Permissões honestas**: só as declaradas no manifest; rede só com `bpy.app.online_access`.

## Exemplo no repositório

`wf_reference` cria o empty com `hide_render = True` (a referência não aparece no render), reaproveita a imagem com `check_existing=True` e a coleção com `ensure_collection`. Os testes `test_import_image_twice_reuses_collection_and_image` e `test_import_image_missing_file_cancels_without_creating_objects` provam isso.

## Erros comuns

- Limpar a cena "para começar do zero".
- Renomear o objeto do usuário para o padrão da etapa.
- Handler registrado no `register` e esquecido no `unregister`.
