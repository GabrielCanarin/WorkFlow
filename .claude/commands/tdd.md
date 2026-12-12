---
description: Builds a feature through the TDD flow (red test → green → refactor)
argument-hint: "<feature description>"
---

Build through the TDD flow: **$ARGUMENTS**

1. **Identify the target stage** (`addons/wf_<stage>/`). New stage: run `/new-stage` first.
2. **Separate the rule from Blender.** Whatever can be computed from values goes to `core/` (test without a scene). Whatever touches datablocks goes to `services/` and is exercised through the operator (`pytest.mark.blender` test). User configuration becomes a property in `properties.py`.
3. **Write ONE failing test** describing the next behavior (`.claude/rules/tests.md`).
4. **Confirm red** for the right reason: `uv run pytest tests/wf_<stage>/test_<file>.py -q`. Import errors or typos do not count as red.
5. **Minimal implementation** that makes the test pass.
6. **Confirm green** with the same run.
7. **Refactor** while green: names, duplication, large functions, rules in the wrong layer.
8. **Repeat** from step 3 until the feature is complete.
9. At the end: `uv run ruff check . && uv run ruff format --check . && uv run pytest`.

Rules:
- One behavior per cycle. Do not write five tests at once.
- Core before edges: the pure test comes before the scene test.
- Found a bad design midway: stop, refactor while green, continue.
