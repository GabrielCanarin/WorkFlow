# Começando

## Requisitos

| Ferramenta | Versão | Para quê |
|---|---|---|
| [uv](https://docs.astral.sh/uv/) | atual | Instala Python 3.13 e as dependências de desenvolvimento |
| Git | atual | Versionamento |
| Blender | 5.2 LTS ou mais novo | Usar e testar manualmente as extensões |

O Blender instalado não é necessário para rodar testes nem gerar os zips: o ambiente usa o `bpy` do PyPI (ADR 0003).

## Primeira vez

```bash
git clone https://github.com/GabrielCanarin/WorkFlow..git
cd WorkFlow.
uv sync
uv run pytest
```

Tudo verde significa ambiente pronto. O `uv sync` baixa o `bpy` (algumas centenas de MB) uma vez.

## Testar no Blender de verdade

Durante o desenvolvimento, aponte o Blender para a pasta do add-on em vez de instalar o zip a cada mudança:

1. Gere o zip: `uv run python scripts/build.py wf_reference`.
2. No Blender: Edit → Preferences → Get Extensions → menu ▾ → Install from Disk → `dist/wf_reference-<versão>.zip`.
3. Depois de mudar o código, gere o zip de novo e reinstale. Para iterar mais rápido, crie um repositório local de extensões (Preferences → Get Extensions → Repositories → `+` → Add Local Repository) numa pasta que contenha um link simbólico para `addons/wf_reference`, e reinicie o Blender a cada mudança.

## Próximos passos

- Arquitetura: `docs/arquitetura.md`.
- Criar uma etapa: `docs/guias/criando-uma-etapa.md`.
