# ADR 0002: Camadas core, services, operators e ui

- **Status:** Aceito
- **Data:** 2026-12-12

## Contexto

Add-ons do Blender costumam concentrar tudo no `execute` do operator: leitura do contexto, cálculo, alteração de dados e mensagens. Isso impede teste sem Blender, depende do contexto da interface e espalha regra entre arquivos de UI.

## Decisão

Toda etapa segue `ui → operators → services → core`, com `properties.py` para configuração:

- `core/`: Python puro, sem `bpy`.
- `services/`: API de dados do Blender, sem `bpy.context` e sem `bpy.ops`.
- `operators/`: um operator por arquivo, fino.
- `ui/`: só desenho.

Regras detalhadas em `.claude/rules/` e exemplo vivo em `addons/wf_reference/`.

## Alternativas consideradas

### Estrutura plana (`operators.py`, `panels.py`, `utils.py`)

- **Prós:** comum em tutoriais, menos pastas.
- **Contras:** `utils.py` vira depósito; nada impede `bpy.context` em qualquer lugar.
- **Por que não:** não escala para etapas com geometria e regras de verdade.

### Clean Architecture completa com interfaces e injeção

- **Prós:** isolamento máximo.
- **Contras:** abstrações sem segundo uso; o Blender já é a infraestrutura única.
- **Por que não:** complexidade especulativa.

## Consequências

- **Positivas:** regra testável em milissegundos; operators curtos e previsíveis; a IA sabe onde cada código mora.
- **Negativas:** mais arquivos por etapa; exige disciplina na revisão (agente `architecture-guard`).

## Como reverter

Mover o conteúdo das camadas para os arquivos que as usam e apagar as regras correspondentes.
