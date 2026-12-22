---
description: Creates a branch from main, commits and opens the pull request
argument-hint: "<BranchName> [commit message]"
---

Arguments: **$ARGUMENTS**. The first one is the branch name in English, PascalCase. The rest, if any, is the commit message. No name: ask, do not invent one.

1. **Diagnose**: `git status`, `git branch --show-current`, `git diff --stat`. Nothing changed: stop and say so.
2. **Verify**: `/run-tests`. If it fails, stop and show it. Make sure no secret, `.blend` or binary is in the diff (README pictures in `docs/images/` are the exception).
3. **Branch**: from an up-to-date `main` (`git checkout main && git pull`), create `DDMM-BranchName` using the system date (`date +%d%m`, or `Get-Date -Format "ddMM"` in PowerShell). If it exists, add a `-2` suffix.
4. **Commit**: Conventional Commits, imperative, lowercase, no trailing period. Scope = add-on or area: `feat(wf_create): add a normal map`, `docs(rules): clarify service boundaries`. Follow "Commit authorship" in `CLAUDE.md`: no AI as author or co-author.
5. **PR**: `git push -u origin <branch>` and open the PR against `main` with a summary of what changed and how it was tested.
6. **Merge** only when the user says so, with squash.

Do not: commit directly to `main`, `push --force`, `reset --hard`, `branch -D`, resolve conflicts on your own, or commit with a red suite.
