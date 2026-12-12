---
paths:
  - "addons/*/blender_manifest.toml"
---

# Regra: `blender_manifest.toml`

Toda etapa é uma extensão do Blender. O manifest é a identidade dela. `tests/test_manifests.py` garante as regras abaixo.

## Padrão obrigatório

```toml
schema_version = "1.0.0"

id = "wf_<etapa>"
version = "0.1.0"
name = "WorkFlow <Etapa>"
tagline = "Stage N: <o que entrega, em inglês>"
maintainer = "Gabriel Canarin Salazar"
type = "add-on"
website = "https://github.com/GabrielCanarin/WorkFlow."

tags = ["3D View"]

blender_version_min = "5.2.0"

license = ["SPDX:GPL-3.0-or-later"]
copyright = ["2026 Gabriel Canarin Salazar"]
```

- `id` igual ao nome da pasta, com prefixo `wf_`.
- `version` em SemVer: correção sobe o patch, função nova sobe o minor, quebra de contrato entre etapas sobe o major.
- `blender_version_min` é o mesmo em todas as etapas (ADR 0004). Mudou: mude em todas e no teste.
- `tagline` com até 64 caracteres, sem ponto final.
- `tags` só da lista oficial do Blender.
- `[permissions]` só o que a etapa usa, com motivo curto sem ponto final: `files` (ler/gravar disco), `network`, `clipboard`. Usou rede: cheque `bpy.app.online_access` antes.
- Wheels de terceiros só com ADR, em `wheels = [...]`, para todas as plataformas declaradas.

## Proibições

- `bl_info` no `__init__.py`.
- Permissão declarada "por garantia".
- Versão do Blender diferente entre etapas.

## Checklist

- [ ] `uv run pytest tests/test_manifests.py` verde
- [ ] `uv run python scripts/build.py wf_<etapa>` gera o zip sem aviso
