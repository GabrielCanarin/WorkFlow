# Pilar 5: Test-first em duas camadas

## Problema

Add-on testado só clicando na interface quebra em silêncio a cada versão do Blender e a cada refatoração. E teste que precisa abrir o Blender inteiro é lento demais para rodar o tempo todo.

## Regra

Nada de código de produção sem um teste que falhou antes. Os testes têm duas camadas:

| Camada | Alvo | Como roda | Velocidade |
|---|---|---|---|
| Núcleo | `core/` | pytest, sem cena | milissegundos |
| Integração | `services/` + `operators/` | pytest com `bpy` do PyPI, cena vazia de fábrica | décimos de segundo |

Políticas da coleção (`tests/test_manifests.py`, `tests/test_contract.py`) rodam junto e valem para toda etapa nova automaticamente.

## Como aplicar

- Ciclo: teste vermelho → implementação mínima → verde → refatora (`/tdd`).
- Operator é testado pela porta da frente (`bpy.ops.wf_<etapa>.<acao>`), inclusive os caminhos de erro.
- Entrada gerada no próprio teste (`make_image` em `tests/wf_reference/conftest.py`).
- CI roda lint e a suíte inteira em todo PR (`.github/workflows/ci.yml`).

## Exemplo no repositório

`tests/wf_reference/test_framing.py` cobre o núcleo; `tests/wf_reference/test_import_image.py` cobre o operator, incluindo arquivo inexistente e extensão não suportada.

## Erros comuns

- Escrever o teste depois e vê-lo passar de primeira (não prova nada).
- Testar `core/` abrindo cena.
- `skip` para "resolver depois".
