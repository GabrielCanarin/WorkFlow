# Arquitetura

Visão geral em uma página. O porquê de cada decisão está em `docs/pilares/` e em `docs/decisions/`.

## Uma coleção de extensões

```text
imagem ──► wf_reference ──► (etapa 2) ──► (etapa 3) ──► ... ──► asset para engine
              │                 │
              └── .blend ───────┘   as etapas conversam só pelo arquivo (docs/pipeline.md)
```

Cada etapa é uma extensão do Blender em `addons/wf_<etapa>/`, com manifest próprio, instalável sozinha. Nenhuma importa outra.

## Camadas dentro de uma etapa

```text
ui ──────► operators ──────► services ──────► core
 │             │                               ▲
 └─────────────┴──────► properties ────────────┘
```

| Camada | Pasta | Papel | Conhece o Blender? | Teste |
|---|---|---|---|---|
| Core | `core/` | Regra: cálculo, validação, decisão, contrato | Não | pytest puro |
| Services | `services/` | Adapter: aplica a regra nos datablocks pela API de dados | Dados (`bpy.data`, `bmesh`) | pytest + `bpy` |
| Properties | `properties.py` | Configuração do usuário (`PropertyGroup` na `Scene`) | Tipos de propriedade | coberto pelos operators |
| Operators | `operators/` | Command: contexto → core/services → seleção e report | Contexto e operadores | `bpy.ops` em teste |
| UI | `ui/` | View: desenha propriedades e botões | Layout | registro coberto |

Regras de dependência:

- O dado de configuração **desce**: `properties` → operator → `core`/`services` como parâmetro.
- O resultado **sobe**: service devolve o datablock, operator seleciona e reporta.
- `core/` não depende de nada; `services/` nunca chama `bpy.context` nem `bpy.ops`; `ui/` nunca altera dados.

## Ciclo de vida

1. O Blender carrega a extensão como `bl_ext.<repositorio>.wf_<etapa>` e chama `register()` do `__init__.py`.
2. `register()` registra `properties` → `operators` → `ui`. A configuração da etapa aparece em `Scene.wf_<etapa>`.
3. O usuário ajusta a configuração no painel da aba `WorkFlow` e dispara o operator.
4. O operator valida, chama núcleo e services, e o Blender grava um passo de undo.
5. `unregister()` desfaz tudo na ordem inversa.

## Exemplo: `wf_reference`

| Arquivo | Camada | O que faz |
|---|---|---|
| `addons/wf_reference/core/framing.py` | core | Calcula tamanho, posição e rotação da referência |
| `addons/wf_reference/core/images.py` | core | Extensões aceitas e nome do objeto |
| `addons/wf_reference/core/contract.py` | core | Chaves do contrato entre etapas |
| `addons/wf_reference/services/reference.py` | services | Carrega a imagem, garante a coleção, cria o empty |
| `addons/wf_reference/properties.py` | properties | Altura, opacidade e vista |
| `addons/wf_reference/operators/import_image.py` | operators | `wf_reference.import_image` |
| `addons/wf_reference/ui/panel.py` | ui | Painel "Reference" na aba `WorkFlow` |

## Ferramentas

| Ferramenta | Papel | Onde está a versão |
|---|---|---|
| Blender 5.2 LTS | Alvo mínimo das extensões | `blender_version_min` nos manifests (ADR 0004) |
| Python 3.13 | Mesmo do Blender 5.2 | `requires-python` no `pyproject.toml` |
| `uv` | Ambiente e dependências de desenvolvimento | `uv.lock` |
| `bpy` (PyPI) | Blender como módulo para testes e build | `pyproject.toml` (ADR 0003) |
| `pytest` | Testes | `pyproject.toml` |
| `ruff` | Lint e formatação | `pyproject.toml` |
| GitHub Actions | CI em todo PR | `.github/workflows/ci.yml` |
