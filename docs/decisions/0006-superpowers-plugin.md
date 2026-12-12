# ADR 0006: Superpowers plugin for the development workflow

- **Status:** Accepted
- **Date:** 2026-12-12

## Context

The repository rules say **what** good code looks like (layers, file types, tests). They say little about **how** an AI session should work: when to stop and design, how to plan multi-step work, how to debug, and how to prove something is done. [Superpowers](https://github.com/obra/superpowers) is a Claude Code plugin with skills for exactly that: brainstorming, writing and executing plans, test-driven development, systematic debugging, verification before completion and code review. The maintainer already uses it in the Base repository.

## Decision

- Enable `superpowers@claude-plugins-official` in `.claude/settings.json` (`enabledPlugins`). It is listed in Anthropic's official plugin marketplace, which Claude Code knows by default, and it is MIT licensed (version 7.1.0 checked on 2026-12-12).
- Superpowers drives the workflow; the repository rules decide the details. On conflict, the repository rule wins.
- Specs and plans from the skills live in `docs/superpowers/specs/` and `docs/superpowers/plans/`, in English.
- Worktrees live in `.worktrees/`, ignored by git.
- Finishing a branch always means pushing and opening a PR (`/commit`), never a local merge into `main`.

The mapping between skills and rules is in `CLAUDE.md`.

## Alternatives considered

### Write our own workflow skills

- **Pros:** fully tailored to the project.
- **Cons:** a lot of text to write and maintain; Superpowers is already tested and maintained.
- **Why not:** the project-specific parts already live in `.claude/rules/` and `.claude/commands/`.

### Copy the Superpowers skills into `.claude/skills/`

- **Pros:** pinned and versioned with the repository.
- **Cons:** no upstream updates; duplicated third-party content in the repository.
- **Why not:** the plugin marketplace already pins and updates it.

### Do nothing

The rules stay, but each session decides on its own when to plan, debug or verify, with uneven results.

## Consequences

- **Positive:** consistent sessions: design before code, plans for multi-step work, red/green TDD, evidence before "done".
- **Negative:** another tool that can change upstream; its skills can suggest flows that differ from ours (local merge, branch names), handled by the precedence rule.
- **Neutral:** a `docs/superpowers/` folder appears as specs and plans are written.

## How to revert

Remove `enabledPlugins` from `.claude/settings.json`, the Superpowers section of `CLAUDE.md`, the README mentions and `.worktrees/` from `.gitignore`.
