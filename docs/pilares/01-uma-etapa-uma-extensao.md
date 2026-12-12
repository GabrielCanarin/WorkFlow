# Pilar 1: Uma etapa, uma extensão

## Problema

Um add-on único que faz tudo, da imagem à exportação, cresce sem limite: cada mudança arrisca quebrar uma etapa que não tem nada a ver, o usuário instala o que não usa e ninguém consegue testar uma parte isolada.

## Regra

Cada etapa do pipeline é uma extensão do Blender própria, em `addons/wf_<etapa>/`, com manifest, versão e testes próprios. Etapas não importam umas às outras; elas se encadeiam pelo contrato de dados no `.blend`.

## Como aplicar

- Etapa nova começa com `/nova-etapa <nome>`.
- A entrada de uma etapa é encontrada pela marca `wf_stage` da etapa anterior (`docs/pipeline.md`).
- A etapa funciona mesmo sem as outras instaladas; entrada ausente vira `poll` falso ou mensagem clara.
- Código parecido em duas etapas é duplicado e testado nas duas. Se crescer, ADR antes de qualquer pacote compartilhado.

## Exemplo no repositório

`addons/wf_reference/` registra sozinha, marca o empty com `wf_stage = "reference"` e o coloca em `WF Reference`. Nenhum import fora do próprio pacote.

## Erros comuns

- `from wf_reference.core import contract` dentro de outra etapa.
- Procurar a referência por `bpy.data.objects["REF_..."]` em vez da marca.
- Criar "um utilitário comum" importado por todas as etapas: as extensões deixam de ser instaláveis sozinhas.
