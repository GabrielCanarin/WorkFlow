# Regras por tipo de arquivo

Uma regra por tipo de arquivo do repositório. Cada uma diz **onde o arquivo vive, como se chama, o que deve conter, o que nunca pode conter** e o checklist antes de considerá-lo pronto. As regras com `paths` no frontmatter carregam sozinhas quando um arquivo daquele tipo é tocado; na dúvida, leia aqui.

**Leia a regra do tipo antes de criar ou alterar um arquivo daquele tipo.** Não é sugestão: é o padrão de escrita do repositório.

## Add-on (`addons/wf_<etapa>/`)

| Regra | Arquivo | Camada |
|---|---|---|
| `python.md` | todo `*.py` | estilo, nomes, tipos, comentários, imports |
| `core.md` | `core/*.py` | regra pura, sem Blender |
| `services.md` | `services/*.py` | operações sobre datablocks pela API de dados |
| `operators.md` | `operators/*.py` | ação do usuário: contexto → service → report |
| `ui.md` | `ui/*.py` | painéis e menus, só desenho |
| `properties.md` | `properties.py`, `preferences.py` | configuração declarada |
| `registro.md` | `__init__.py` | register/unregister |
| `manifest.md` | `blender_manifest.toml` | identidade, versão, permissões |
| `performance.md` | `services/*.py`, `core/*.py` | malha grande, loops, numpy |
| `etapas.md` | `addons/**` | anatomia de uma etapa e contrato entre etapas |

## Apoio

| Regra | Arquivo |
|---|---|
| `testes.md` | `tests/**/*.py` |
| `scripts.md` | `scripts/*.py` |
| `markdown-docs.md` | `**/*.md` |

## Cabeçalho de arquivo

Uma a três linhas de comentário no topo dizendo **o que o arquivo é e para que serve**, quando o nome não conta a história toda. Exemplo vivo: `addons/wf_reference/services/reference.py`.

```python
# Creates the reference empty from an image using only the data API, never bpy.context or bpy.ops.
```

| | Tipos |
|---|---|
| **Obrigatório** | service, script, módulo de `core/` com cálculo não óbvio |
| **Dispensável** | operator, panel, property group, `__init__.py` e teste de nome óbvio |

Fora o cabeçalho e o comentário de **porquê** (workaround de bug do Blender com link, decisão contraintuitiva), **não se escreve comentário**. Docstring também não: o nome da função, os tipos e o teste dizem o que ela faz. A descrição que o usuário vê fica em `bl_description` e no `description=` das propriedades.

## Checklist universal

Vale para todo arquivo. O checklist de cada regra acrescenta só o específico.

- [ ] Teste escrito antes e visto falhando pela asserção, não por erro de import
- [ ] Dependências na direção `ui → operators → services → core`; `core/` sem Blender
- [ ] Imports relativos dentro do add-on; nenhum import de outro `wf_*`
- [ ] Cabeçalho onde a tabela exige; nenhum comentário repetindo o código; nenhum código comentado
- [ ] Solução mais simples para o problema de hoje, sem abstração especulativa nem código morto
- [ ] Nomes em inglês, no padrão de prefixo `wf_<etapa>` / `WF_<ETAPA>_`
- [ ] `uv run ruff check .`, `uv run ruff format --check .` e `uv run pytest` verdes

## Criar uma regra nova

Tipo de arquivo novo precisa de regra antes de virar padrão. Copie o formato de qualquer regra desta pasta (frontmatter `paths`, Padrão obrigatório, Exemplo canônico, Proibições, Checklist) e adicione a linha na tabela acima.
