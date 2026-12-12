# Pilar 3: Dados explícitos, nunca contexto escondido

## Problema

`bpy.context` muda conforme a área, o modo e a janela; `bpy.ops` depende disso tudo, falha em background e grava undo a cada chamada. Código que lê contexto escondido funciona no clique e quebra no teste, no script e no batch.

## Regra

Só o operator (e o `draw` da UI) lê `bpy.context`. Ele extrai o que precisa (`context.scene`, objetos selecionados) e passa como parâmetro. Services trabalham com a API de dados: `bpy.data`, propriedades dos datablocks, `bmesh`, `foreach_get`.

## Como aplicar

- Assinatura de service sempre explícita: `ensure_collection(scene, name)`, nunca `ensure_collection()` lendo a cena ativa.
- Precisa de um efeito que só existe como operador do Blender: isole numa função com comentário de porquê e teste, e procure a alternativa por dados antes.
- Não guarde datablock em variável entre execuções: depois de um undo, a referência Python pode apontar para memória liberada.

## Exemplo no repositório

`addons/wf_reference/operators/import_image.py` lê `context.scene.wf_reference` e passa `context.scene` para `reference.ensure_collection`. O service cria o objeto com `bpy.data.objects.new`, sem `bpy.ops.object.empty_add`.

## Erros comuns

- `bpy.context.active_object` dentro de service.
- `bpy.ops.object.select_all` para limpar seleção (use `select_set(False)` nos objetos).
- Cache global de `bpy.types.Object`.
