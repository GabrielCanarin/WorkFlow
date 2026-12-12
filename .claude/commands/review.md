---
description: Revisa o diff atual contra as regras do repositório
---

Revise as mudanças atuais (`git diff main...HEAD` mais o que não foi commitado).

1. Rode `/rodar-testes`.
2. Chame o subagente `architecture-guard` sobre o diff.
3. Para cada arquivo tocado, confira o checklist da regra do tipo em `.claude/rules/`.
4. Confira os itens que o lint não pega:
   - teste novo para cada comportamento novo, visto vermelho antes;
   - nenhum comentário que repete o código, nenhuma docstring decorativa;
   - nomes inteiros e em inglês;
   - docs (`README.md`, `docs/pipeline.md`, ADR) atualizadas se o comportamento ou o contrato mudou;
   - `version` do manifest coerente com a mudança.

Formato: lista de achados com arquivo e linha, severidade (bloqueia / melhorar / observação) e sugestão. Feche com veredito: pronto para PR ou precisa de correção. Não altere código.
