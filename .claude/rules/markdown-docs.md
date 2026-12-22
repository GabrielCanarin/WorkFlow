---
paths:
  - "**/*.md"
---

# Rule: Markdown documentation

## Required standard

- Language: **English**. The only exception is `README.pt-BR.md`, the Portuguese translation of `README.md` (ADR 0005).
- `README.md` and `README.pt-BR.md` start with a language switcher right below the title (`**English** | [Português](README.pt-BR.md)` and the reverse) and are updated together in the same commit.
- One H1 per file. No skipped heading levels.
- Short paragraphs, full sentences, no emoji.
- Code blocks always declare a language (` ```python `, ` ```bash `, ` ```toml `, ` ```text `).
- Repository files are cited by relative path in backticks (`docs/pipeline.md`). Every cited path exists.
- Tables for enumerable facts (folders, properties, commands); prose to explain why.

## Fixed structures

- **Pillar** (`docs/pillars/*.md`): Problem → Rule → How to apply → Example in the repository → Common mistakes.
- **ADR** (`docs/decisions/NNNN-*.md`): template in `docs/decisions/0000-template.md`.
- **Rule** (`.claude/rules/*.md`): `paths` frontmatter → Required standard → Canonical example → Prohibited → Checklist (empty sections may be dropped).

## Prohibited

- Documenting something as existing when it does not exist yet. Plans are marked as plans.
- Duplicating content across docs: link to the single source.
- Images anywhere but `docs/images/`, which holds the README pictures. Each one shows a real result or the real interface, and stays under 5 MB.
- Documentation in any language other than English, except `README.pt-BR.md`.
