---
description: Desenvolve uma feature pelo fluxo TDD (teste vermelho → verde → refatora)
argument-hint: "<descrição da feature>"
---

Desenvolva pelo fluxo TDD: **$ARGUMENTS**

1. **Identifique a etapa alvo** (`addons/wf_<etapa>/`). Etapa nova: `/nova-etapa` antes.
2. **Separe a regra do Blender.** O que dá para calcular com valores vai para `core/` (teste sem cena). O que mexe em datablock vai para `services/` e é exercitado pelo operator (teste `pytest.mark.blender`). Configuração do usuário vira propriedade em `properties.py`.
3. **Escreva UM teste que falha** descrevendo o próximo comportamento (`.claude/rules/testes.md`).
4. **Confirme o vermelho** pelo motivo certo: `uv run pytest tests/wf_<etapa>/test_<arquivo>.py -q`. Erro de import ou de digitação não conta como vermelho.
5. **Implementação mínima** que faz o teste passar.
6. **Confirme o verde** com a mesma execução.
7. **Refatore** no verde: nomes, duplicação, função grande, regra na camada errada.
8. **Repita** do passo 3 até a feature completa.
9. Ao final: `uv run ruff check . && uv run ruff format --check . && uv run pytest`.

Regras:
- Um comportamento por ciclo. Não escreva cinco testes de uma vez.
- Núcleo antes de borda: o teste puro vem antes do teste com cena.
- Descobriu design ruim no meio: pare, refatore no verde, continue.
