---
description: Cria branch a partir da main, commita e abre o pull request
argument-hint: "<NomeDaBranch> [mensagem do commit]"
---

Argumentos: **$ARGUMENTS**. O primeiro é o nome da branch em inglês, PascalCase. O resto, se houver, é a mensagem do commit. Sem nome: pergunte, não invente.

1. **Diagnóstico**: `git status`, `git branch --show-current`, `git diff --stat`. Nada modificado: pare e avise.
2. **Verificação**: `/rodar-testes`. Falhou: pare e mostre. Confira que nenhum segredo, `.blend` ou binário entrou no diff.
3. **Branch**: a partir da `main` atualizada (`git checkout main && git pull`), crie `DDMM-NomeEmIngles` com a data do sistema (`date +%d%m`, ou `Get-Date -Format "ddMM"` no PowerShell). Já existe: sufixe `-2`.
4. **Commit**: Conventional Commits em inglês, imperativo, minúsculo, sem ponto final. Escopo = etapa ou área: `feat(wf_reference): add side view placement`, `docs(rules): clarify service boundaries`.
5. **PR**: `git push -u origin <branch>` e abra o PR para `main` com resumo do que mudou e como foi testado.
6. **Merge** só quando o usuário mandar, com squash.

Não faça: commit direto na `main`, `push --force`, `reset --hard`, `branch -D`, resolver conflito sozinho, commitar com a suíte vermelha.
