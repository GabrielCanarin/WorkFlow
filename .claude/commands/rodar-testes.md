---
description: Roda lint e testes e relata as falhas com a causa provável
argument-hint: "[caminho ou expressão -k opcional]"
---

Rode a verificação completa do repositório (ou só o alvo **$ARGUMENTS**, se informado).

1. `uv sync` se o ambiente ainda não existir (`.venv/` ausente).
2. `uv run ruff check .`
3. `uv run ruff format --check .`
4. `uv run pytest $ARGUMENTS -q`

Relatório:
- Resultado de cada passo (verde ou quantos falharam).
- Para cada falha: teste, mensagem, arquivo e linha, e a causa provável em uma frase.
- Não corrija nada sem o usuário pedir. Nunca enfraqueça uma asserção.
