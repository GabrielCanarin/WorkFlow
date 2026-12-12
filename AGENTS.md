# AGENTS.md

Instructions for AI assistants in this repository live in `CLAUDE.md`. Read it first and follow the per-file-type rules in `.claude/rules/`.

Summary for tools that do not load `CLAUDE.md` automatically:

- One Blender add-on per stage in `addons/wf_<stage>/`; stages never import each other.
- Layers: `ui → operators → services → core`; `core/` has no `bpy`.
- Test-first: `uv run pytest`; lint: `uv run ruff check . && uv run ruff format --check .`.
- Code and documentation in English (only `README.pt-BR.md` is in Portuguese); no comments that repeat the code.
