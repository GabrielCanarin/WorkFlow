---
description: Reviews the current diff against the repository rules
---

Review the current changes (`git diff main...HEAD` plus anything uncommitted).

1. Run `/run-tests`.
2. Call the `architecture-guard` subagent on the diff.
3. For each touched file, go through the checklist of its rule in `.claude/rules/`.
4. Check what lint does not catch:
   - a new test for each new behavior, seen red first;
   - no comments repeating the code, no decorative docstrings;
   - full names, everything in English;
   - docs (`README.md` and `README.pt-BR.md` together, `docs/pipeline.md`, ADRs) updated if behavior or the contract changed;
   - manifest `version` consistent with the change.

Format: a list of findings with file and line, severity (blocking / improve / note) and a suggestion. Close with a verdict: ready for PR or needs fixes. Do not change code.
