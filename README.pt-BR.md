# WorkFlow.

[English](README.md) | **Português**

Coleção de add-ons para o [Blender](https://www.blender.org/) que levam uma **imagem** até um **asset pronto para engine**, com **um plugin por etapa** do processo.

Cada etapa é uma extensão do Blender independente: instale só as que precisar, ou todas para ter o fluxo completo. O repositório também é uma base de regras para desenvolver add-ons com IA: arquitetura em camadas, test-first, lint e convenções que o assistente (Claude Code, ou qualquer ferramenta que leia `AGENTS.md`) segue sozinho.

## Etapas

| # | Extensão | O que faz | Status |
|---|---|---|---|
| 1 | `wf_reference` | Carrega uma imagem como referência dimensionada (frente, lado ou topo), fora do render | Pronta |
| 2 | `wf_create` | Transforma a imagem de referência em um modelo 3D com textura, com uma engine de IA local | Em andamento |
| 3 | Limpeza e retopologia | Malha otimizada | Plano |
| 4 | UV e texturas | Mapeamento e materiais | Plano |
| 5 | Exportação | Asset pronto para a engine | Plano |

As etapas conversam só pelo arquivo `.blend`, por um contrato de dados descrito em `docs/pipeline.md`.

## Princípios

1. **Uma etapa, uma extensão**: instaláveis e versionadas separadamente.
2. **Núcleo puro, borda fina**: regra em Python puro testável; operators e painéis finos.
3. **Dados explícitos**: nada de contexto escondido nem `bpy.ops` dentro da lógica.
4. **Configuração declarada**: tudo que o usuário ajusta é propriedade, salva no `.blend`.
5. **Test-first em duas camadas**: núcleo sem Blender e integração com o `bpy` headless.
6. **Respeito ao arquivo do usuário**: undo, não destrutivo, idempotente, rápido.

Detalhes (em inglês) em `docs/architecture.md` e `docs/pillars/`.

## Requisitos

- Blender **5.2 LTS** ou mais novo, para usar as extensões.
- Para desenvolver: [uv](https://docs.astral.sh/uv/) e Git. O Blender instalado não é necessário para testar nem empacotar.

## Começando

```bash
uv sync                         # Python 3.13, bpy 5.2, pytest, ruff
uv run pytest                   # suíte completa
uv run ruff check . && uv run ruff format --check .
uv run python scripts/build.py  # gera os zips em dist/
```

Instalar no Blender: **Edit → Preferences → Get Extensions → menu ▾ → Install from Disk** e escolha `dist/wf_<etapa>-<versão>.zip`. O painel aparece na aba **WorkFlow** da sidebar do 3D View (tecla `N`).

Guia completo (em inglês): `docs/guides/getting-started.md`.

## Estrutura

| Caminho | Propósito |
|---|---|
| `addons/wf_<etapa>/` | Uma extensão por etapa (`core/`, `services/`, `operators/`, `ui/`, `properties.py`, manifest) |
| `tests/` | Testes por etapa e políticas da coleção |
| `scripts/build.py` | Valida e empacota as extensões |
| `docs/` | Arquitetura, pipeline, pilares, padrões de projeto, guias e ADRs |
| `.claude/` | Regras por tipo de arquivo, comandos, subagentes e permissões do assistente |
| `CLAUDE.md`, `AGENTS.md` | Ponto de entrada para assistentes de IA |

## Desenvolvendo com IA

O `CLAUDE.md` orienta o assistente; as regras em `.claude/rules/` carregam sozinhas por tipo de arquivo. O projeto também habilita o plugin [Superpowers](https://github.com/obra/superpowers) (brainstorming, planos, TDD, depuração sistemática e code review); o Claude Code oferece a instalação quando você confia na pasta.

| Comando | Faz |
|---|---|
| `/new-stage <nome>` | Estrutura completa de uma etapa nova |
| `/tdd <feature>` | Ciclo teste vermelho → verde → refatora |
| `/run-tests` | Lint e suíte com relatório de falhas |
| `/package [wf_<etapa>]` | Testa, valida e gera os zips |
| `/review` | Revisão do diff contra as regras |
| `/commit <Branch>` | Branch, commit e pull request |

## Contribuindo

O projeto é aberto: qualquer pessoa pode fazer fork, modificar e enviar melhorias por pull request, seguindo as regras de `CLAUDE.md`. Código e documentação são escritos em inglês. Sugestões e bugs podem ser abertos em *Issues*.

## Licença

Este projeto é distribuído sob a **GNU General Public License v3.0 ou posterior (GPL-3.0-or-later)**. Veja o arquivo [LICENSE](LICENSE).

Em resumo: qualquer pessoa pode usar, copiar, estudar, modificar e redistribuir o código, inclusive em forks, desde que as versões distribuídas continuem abertas sob a mesma licença.
