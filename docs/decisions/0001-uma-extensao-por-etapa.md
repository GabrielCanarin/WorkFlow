# ADR 0001: Uma extensão do Blender por etapa

- **Status:** Aceito
- **Data:** 2026-12-12

## Contexto

O WorkFlow. leva uma imagem até um asset pronto para engine passando por várias etapas (referência, modelagem, retopologia, UV e texturas, exportação). O usuário pode querer só uma parte do processo, e cada etapa evolui em ritmo próprio.

## Decisão

Cada etapa é uma extensão do Blender separada em `addons/wf_<etapa>/`, com `blender_manifest.toml`, versão e testes próprios. Etapas não importam umas às outras; elas se encadeiam por um contrato de dados no `.blend` (`docs/pipeline.md`).

## Alternativas consideradas

### Um add-on único com módulos por etapa

- **Prós:** código compartilhado fácil, uma instalação só.
- **Contras:** instala tudo para usar uma parte; mudança numa etapa exige nova versão de todas; acoplamento cresce sem perceber.
- **Por que não:** contraria o objetivo de "um plugin por etapa".

### Extensões separadas com um pacote comum importado por todas

- **Prós:** sem duplicação.
- **Contras:** extensões do Blender são isoladas (`bl_ext.<repo>.<id>`) e devem ser autocontidas; um pacote comum vira dependência de instalação e de versão entre todas.
- **Por que não:** custo alto para pouco código repetido. Pode ser revisto se a duplicação crescer.

## Consequências

- **Positivas:** etapas instaláveis e versionáveis sozinhas; falha isolada; testes por etapa.
- **Negativas:** pequenas duplicações (ex.: `core/contract.py` em cada etapa), mitigadas por `tests/test_contract.py`.

## Como reverter

Unir as pastas num pacote com subpacotes por etapa e um manifest só.
