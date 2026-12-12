---
description: Cria a estrutura de uma nova etapa (extensão) em addons/
argument-hint: "<nome_da_etapa_em_snake_case>"
---

Crie uma nova etapa chamada: **$ARGUMENTS**

Pré-requisitos: nome em inglês, `snake_case`, curto e descrevendo o que a etapa entrega (ex.: `blockout`, `retopology`, `export`). O id será `wf_$ARGUMENTS`. Se `addons/wf_$ARGUMENTS/` já existe, pare e avise.

Passos (siga `.claude/rules/etapas.md`; `addons/wf_reference/` é a referência viva):

1. Confira em `docs/pipeline.md` qual é a posição da etapa, o que ela recebe e o que entrega. Se não estiver lá, pergunte ao usuário e atualize o documento primeiro.
2. Crie a árvore de `addons/wf_$ARGUMENTS/` e `tests/wf_$ARGUMENTS/` exatamente como na anatomia da regra.
3. Escreva o `blender_manifest.toml` pelo modelo de `.claude/rules/manifest.md`.
4. Escreva `core/contract.py` com as chaves compartilhadas (`STAGE_KEY`, `SOURCE_IMAGE_KEY`), o `STAGE` e o `COLLECTION_NAME` da etapa.
5. Rode `uv run pytest tests/test_manifests.py tests/test_contract.py` e confirme verde.
6. Pergunte ao usuário os primeiros comportamentos da etapa, se ainda não estiverem claros.
7. Desenvolva cada comportamento pelo fluxo `/tdd`: núcleo primeiro, depois service, operator e painel.
8. Atualize `README.md` e `docs/pipeline.md` (status da etapa).
9. Rode `uv run ruff check .`, `uv run ruff format --check .`, `uv run pytest` e `uv run python scripts/build.py wf_$ARGUMENTS`.

Checklist final:
- [ ] Nenhum import de outra etapa
- [ ] Saída marcada com o contrato e testada
- [ ] Suíte e lint verdes; zip gerado
