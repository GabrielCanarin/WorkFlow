---
description: Runs lint and tests and reports failures with their likely cause
argument-hint: "[optional path or -k expression]"
---

Run the full repository check (or only the target **$ARGUMENTS**, if given).

1. `uv sync` if the environment does not exist yet (`.venv/` missing).
2. `uv run ruff check .`
3. `uv run ruff format --check .`
4. `uv run pytest $ARGUMENTS -q`

Report:
- The result of each step (green or how many failed).
- For each failure: test, message, file and line, and the likely cause in one sentence.
- Do not fix anything unless the user asks. Never weaken an assertion.
