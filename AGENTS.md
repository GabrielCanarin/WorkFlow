# AGENTS.md

As instruções para assistentes de IA deste repositório estão em `CLAUDE.md`. Leia-o primeiro e siga as regras por tipo de arquivo em `.claude/rules/`.

Resumo para quem não carrega o `CLAUDE.md` automaticamente:

- Um add-on do Blender por etapa em `addons/wf_<etapa>/`; etapas não importam umas às outras.
- Camadas: `ui → operators → services → core`; `core/` sem `bpy`.
- Test-first: `uv run pytest`; lint: `uv run ruff check . && uv run ruff format --check .`.
- Código em inglês, documentação em PT-BR, sem comentários que repetem o código.
