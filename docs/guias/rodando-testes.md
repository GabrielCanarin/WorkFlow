# Rodando testes

## Comandos

```bash
uv run pytest                                   # tudo
uv run pytest tests/wf_reference -q             # uma etapa
uv run pytest -m "not blender"                  # só núcleo e políticas
uv run pytest -k landscape                      # por nome
uv run ruff check . && uv run ruff format --check .
```

## Como funciona

- `pyproject.toml` coloca `addons/` no caminho de import, então os testes importam `wf_reference` como pacote.
- O `bpy` do PyPI é o Blender inteiro como módulo Python, na mesma versão do alvo mínimo (5.2).
- `tests/conftest.py` oferece `clean_scene`: lê as configurações de fábrica com cena vazia antes de cada teste de integração.
- `tests/wf_<etapa>/conftest.py` registra a etapa uma vez por sessão e oferece `scene` e geradores de entrada.

## Problemas comuns

| Sintoma | Causa | Solução |
|---|---|---|
| `ModuleNotFoundError: bpy` | Ambiente não criado | `uv sync` |
| `uv` reclama da versão do Python | `bpy` 5.2 exige Python 3.13 | `uv python install 3.13` |
| Teste passa sozinho e falha na suíte | Estado vazando entre testes | Use a fixture `scene`; não guarde datablock em variável global |
| `RuntimeError` inesperado em `bpy.ops` | O operator reportou `ERROR` | Leia a mensagem; é o texto do `self.report` |
