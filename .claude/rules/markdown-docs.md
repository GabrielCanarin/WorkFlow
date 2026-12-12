---
paths:
  - "**/*.md"
---

# Regra: Documentação Markdown

## Padrão obrigatório

- Idioma: **PT-BR**. Código, identificadores e comandos citados ficam como estão (em inglês).
- Um único H1 por arquivo. Hierarquia sem pular nível.
- Parágrafos curtos, frases completas, sem emoji.
- Bloco de código sempre com linguagem (` ```python `, ` ```bash `, ` ```toml `, ` ```text `).
- Arquivo do repositório citado com caminho relativo entre crases (`docs/pipeline.md`). Todo caminho citado existe.
- Tabela para fatos enumeráveis (pastas, propriedades, comandos); prosa para explicar porquê.

## Estruturas fixas

- **Pilar** (`docs/pilares/*.md`): Problema → Regra → Como aplicar → Exemplo no repositório → Erros comuns.
- **ADR** (`docs/decisions/NNNN-*.md`): modelo em `docs/decisions/0000-template.md`.
- **Regra** (`.claude/rules/*.md`): frontmatter `paths` → Padrão obrigatório → Exemplo canônico → Proibições → Checklist (seção vazia pode sair).

## Proibições

- Documentar como existente o que ainda não existe. Plano é marcado como plano.
- Duplicar conteúdo entre docs: linke a fonte única.
- Imagem ou binário na documentação.
