# WorkFlow. — Guia da IA para este repositório

Coleção de add-ons do Blender (extensões, Blender 5.2 LTS+) que levam uma imagem até um asset pronto para engine, **um add-on por etapa**. Este arquivo é o hub: as regras detalhadas estão em `.claude/rules/`, a filosofia em `docs/`.

## Os 6 pilares

1. **Uma etapa, uma extensão**: cada etapa é um add-on independente em `addons/wf_<etapa>/`, instalável sozinho. Etapas nunca importam umas às outras; conversam só pelo contrato de dados. → `docs/pilares/01-uma-etapa-uma-extensao.md`
2. **Núcleo puro, borda fina**: regra vive em `core/` (Python puro, sem `bpy`); `operators/` e `ui/` só traduzem o Blender para o núcleo e de volta. → `docs/pilares/02-nucleo-puro-borda-fina.md`
3. **Dados explícitos, nunca contexto escondido**: `services/` recebem datablocks por parâmetro e usam a API de dados (`bpy.data`, `bmesh`). `bpy.context` só no operator; `bpy.ops` nunca dentro de service. → `docs/pilares/03-dados-explicitos.md`
4. **Configuração declarada**: tudo que o usuário ajusta é `Property` em um `PropertyGroup`; nenhum número mágico espalhado. → `docs/pilares/04-configuracao-declarada.md`
5. **Test-first em duas camadas**: núcleo testado com pytest puro; integração testada com `bpy` headless. Nada nasce sem teste vermelho antes. → `docs/pilares/05-test-first.md`
6. **Respeito ao arquivo do usuário**: toda ação tem undo, não destrói dado do usuário, é idempotente, registra e desregistra limpo e é rápida em malha grande. → `docs/pilares/06-respeito-ao-arquivo.md`

## Mapa do repositório

| Caminho | Propósito |
|---|---|
| `addons/wf_<etapa>/` | Uma extensão por etapa (manifest, `core/`, `services/`, `operators/`, `ui/`, `properties.py`) |
| `addons/wf_reference/` | Etapa 1 e **referência viva**: na dúvida, copie o padrão dela |
| `tests/wf_<etapa>/` | Testes da etapa (fora do add-on, para não irem no zip) |
| `tests/test_manifests.py`, `tests/test_contract.py` | Políticas que valem para todas as etapas |
| `scripts/build.py` | Valida e empacota as extensões em `dist/` |
| `docs/` | Arquitetura, pipeline e contrato entre etapas, pilares, padrões de projeto, guias e ADRs |
| `.claude/rules/` | Padrão de escrita por tipo de arquivo (carregam por glob) |
| `.claude/commands/` | Fluxos: `/nova-etapa`, `/tdd`, `/rodar-testes`, `/empacotar`, `/review`, `/commit` |
| `.claude/agents/` | `architecture-guard` (audita camadas) e `test-writer` (escreve testes) |

## Regra de ouro

Antes de criar ou editar um arquivo, leia a regra do tipo em `.claude/rules/` (índice em `.claude/rules/README.md`): `python.md` vale sempre; depois `core.md`, `services.md`, `operators.md`, `ui.md`, `properties.md`, `registro.md`, `manifest.md`, `testes.md`, `performance.md`, `etapas.md`, `scripts.md`, `markdown-docs.md`.

Na dúvida sobre onde um código mora, leia `docs/arquitetura.md`. Na dúvida sobre como escrever, **copie o padrão do `addons/wf_reference/`**.

## Direção das dependências

```text
ui ──────► operators ──────► services ──────► core
 │             │                               ▲
 └─────────────┴──────► properties ────────────┘
```

- `core/` não importa `bpy`, `bmesh`, `mathutils` nem nada fora da biblioteca padrão.
- `services/` importam `core/` e a API de dados do Blender. Nunca `operators/` nem `ui/`.
- `operators/` leem o contexto, chamam services e reportam. Nunca contêm regra.
- `ui/` só desenha propriedades e botões. Nunca altera dados.
- Imports dentro do add-on são sempre **relativos** (`from ..core import ...`), exigência das extensões.

## Fluxo TDD (obrigatório)

1. Entenda o pedido; se ambíguo, pergunte antes de codar.
2. Decida a camada: regra calculável vai para `core/`; mexer em datablock vai para `services/`.
3. Escreva UM teste que falha (`tests/wf_<etapa>/`).
4. Rode e confirme o vermelho pelo motivo certo.
5. Implementação mínima. 6. Verde. 7. Refatore. 8. Repita.
9. No fim: `ruff check`, `ruff format --check` e a suíte inteira.

Use `/tdd <feature>` para o fluxo guiado.

## Comandos

```bash
uv sync                                  # instala Python 3.13, bpy 5.2, pytest e ruff
uv run pytest                            # suíte completa (núcleo + integração com bpy)
uv run pytest -m "not blender"           # só testes que não abrem cena
uv run ruff check . && uv run ruff format --check .
uv run python scripts/build.py           # zips instaláveis em dist/
```

Teste que falha **nunca** se resolve enfraquecendo a asserção.

## Convenções rápidas

- Código, nomes, mensagens ao usuário e commits em **inglês**; docs, rules e ADRs em **PT-BR**.
- Prefixo de tudo que é registrado: id da extensão `wf_<etapa>`, operador `wf_<etapa>.<acao>`, classe `WF_<ETAPA>_OT_<acao>`, painel `WF_<ETAPA>_PT_<nome>`, grupo `WF_<ETAPA>_PG_<nome>`, propriedade na cena `Scene.wf_<etapa>`.
- Todo painel fica na aba `WorkFlow` da sidebar do 3D View.
- Comentário: no máximo um cabeçalho de 1 a 3 linhas no topo do arquivo, quando o nome não conta a história, e comentário de **porquê** quando o motivo não é dedutível. Nada linha a linha, nada de docstring repetindo o nome, nada de código comentado.
- Type hints em toda função de `core/`, `services/` e `scripts/`.
- Decisão de arquitetura relevante vira ADR em `docs/decisions/`. Código diverge da doc: atualize a doc no mesmo commit.
- Antes de instalar ou subir versão de qualquer ferramenta, confira na web a versão estável atual e registre no ADR ou no `pyproject.toml`.

## Proibições

- Importar outro add-on da coleção (`wf_*`) — o contrato é por dados, ver `docs/pipeline.md`.
- `bpy.ops` dentro de `core/` ou `services/`; `bpy.context` fora de `operators/` e `ui/`.
- Estado global mutável (variável de módulo que guarda estado, cache de datablock em variável global).
- Guardar referência Python a datablock entre execuções (`bpy.types.ID` pode ser liberado a qualquer undo).
- Handler (`bpy.app.handlers`), timer ou `msgbus` sem desregistrar no `unregister`.
- `print` para falar com o usuário — use `self.report` no operator.
- Apagar, renomear ou modificar dado que o usuário não pediu (ver pilar 6).
- Dependência externa sem ADR; se aprovada, entra como wheel declarada no manifest, nunca `pip install` em runtime.
- Acesso a rede sem a permissão `network` no manifest e sem checar `bpy.app.online_access`.
- Commitar `.blend`, imagens ou modelos de teste: fixtures são geradas no próprio teste.
