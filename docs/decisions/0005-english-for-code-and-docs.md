# ADR 0005: Code and documentation in English, README also in Portuguese

- **Status:** Accepted
- **Date:** 2026-12-12

## Context

The project is public and open to contributions from anyone, and the Blender ecosystem (API, manual, extensions platform) works in English. The maintainer speaks Portuguese and wants the project's front page to be readable in both languages.

## Decision

- Code, identifiers, comments, user-facing strings, commits, documentation (`docs/`), AI rules (`CLAUDE.md`, `AGENTS.md`, `.claude/`) and ADRs are written in **English**.
- `README.md` is the main page, in English. `README.pt-BR.md` is its Portuguese translation.
- Both READMEs start with a language switcher right below the title, and they are updated together in the same commit.

## Alternatives considered

### Documentation in Portuguese, code in English

- **Pros:** natural for the maintainer.
- **Cons:** shuts out international contributors; two languages mixed in the same repository.
- **Why not:** the maintainer chose English as the standard.

### Every document in both languages

- **Pros:** full reach in both languages.
- **Cons:** doubles maintenance; translations drift apart.
- **Why not:** only the README is the entry point that needs both.

## Consequences

- **Positive:** one language across the repository; open to anyone; consistent with the Blender ecosystem.
- **Negative:** `README.pt-BR.md` must be kept in sync by hand.

## How to revert

Translate the documentation and update the rule in `.claude/rules/markdown-docs.md` and `CLAUDE.md`.
