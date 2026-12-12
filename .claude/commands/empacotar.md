---
description: Valida e gera o zip instalável de uma ou de todas as etapas
argument-hint: "[wf_<etapa> ...]"
---

Empacote as extensões: **$ARGUMENTS** (todas, se vazio).

1. Rode `/rodar-testes`. Se algo falhar, pare e mostre.
2. Confira se o `version` do `blender_manifest.toml` foi atualizado conforme SemVer (`.claude/rules/manifest.md`) desde a última tag. Se não, pergunte ao usuário a nova versão.
3. `uv run python scripts/build.py $ARGUMENTS`
4. Liste os zips gerados em `dist/` e diga como instalar: Blender → Edit → Preferences → Get Extensions → menu ▾ → Install from Disk.

Não publique em lugar nenhum nem crie release sem o usuário pedir.
