# ADR 0003: Testes e build com o bpy do PyPI, pytest e ruff

- **Status:** Aceito
- **Data:** 2026-12-12

## Contexto

Testar add-on exige o Blender. Rodar a suíte pelo executável (`blender --background --python ...`) obriga cada máquina e o CI a ter o Blender instalado e complica usar pytest com o Python embutido. A Blender Foundation publica o `bpy` no PyPI, o Blender inteiro como módulo, na mesma versão das releases.

## Decisão

- Ambiente de desenvolvimento com `uv`, Python `3.13.*` e o grupo `dev` do `pyproject.toml`: `bpy==5.2.*`, `pytest>=9.2`, `ruff>=0.17`.
- Testes com pytest importando `addons/` como pacotes; integração com cena vazia de fábrica.
- Lint e formatação só com ruff.
- `scripts/build.py` usa a CLI de extensões que vem dentro do `bpy` para validar e gerar os zips.

Versões verificadas no PyPI em 2026-12-12: `bpy` 5.2.5 (linha 5.2, exige Python 3.13), `pytest` 9.2.0, `ruff` 0.17.7.

## Alternativas consideradas

### Rodar testes dentro do executável do Blender

- **Prós:** o mesmo binário que o usuário usa.
- **Contras:** exige Blender instalado no CI; instalar pytest no Python embutido; mais lento.
- **Por que não:** o `bpy` do PyPI cobre o mesmo código com menos atrito.

### `fake-bpy-module` para tipos e mypy

- **Prós:** autocompletar e checagem estática.
- **Contras:** instala um pacote `bpy` falso que conflita com o real.
- **Por que não:** os testes precisam do `bpy` real. Pode entrar num ambiente separado se a checagem de tipos virar necessidade.

## Consequências

- **Positivas:** `uv sync && uv run pytest` em qualquer máquina com Linux, Windows ou macOS; CI simples; build sem Blender instalado.
- **Negativas:** download grande do `bpy`; Python fixo em 3.13 enquanto o alvo for 5.2; o módulo não tem interface, então desenho de painel não é testado visualmente.

## Como reverter

Trocar o `bpy` por um runner que chama o executável do Blender e ajustar `tests/conftest.py`.
