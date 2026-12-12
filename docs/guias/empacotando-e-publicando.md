# Empacotando e publicando

## Gerar os zips

```bash
uv run python scripts/build.py                  # todas as etapas
uv run python scripts/build.py wf_reference     # só uma
```

O script valida o manifest e gera `dist/wf_<etapa>-<versão>.zip` usando a ferramenta de extensões que vem dentro do `bpy`. É o mesmo formato que `blender --command extension build` produz.

## Versionar

Antes de gerar um zip para distribuir, suba o `version` do manifest conforme SemVer (`.claude/rules/manifest.md`) e registre a mudança na descrição do PR.

## Instalar

Blender → Edit → Preferences → Get Extensions → menu ▾ → Install from Disk → escolha o zip.

## Publicar

A publicação (GitHub Releases ou a plataforma oficial de extensões do Blender) ainda não está definida. Quando for, vira ADR e esta página é atualizada.
