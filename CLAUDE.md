# WorkFlow. — AI guide for this repository

A Blender add-on (extension, Blender 5.2 LTS+) that turns **one image into textured 3D models** with AI that runs on the user's own computer. This file is the hub: detailed rules live in `.claude/rules/`, the reasoning in `docs/`.

## Language

**Everything is written in English**: code, identifiers, user-facing messages, commits, documentation, rules, ADRs and comments. The only exception is `README.pt-BR.md`, the Portuguese translation of `README.md`. Whenever `README.md` changes, update `README.pt-BR.md` in the same commit (ADR 0005).

## The 6 pillars

1. **One plugin, independent cards**: the project ships one extension, `addons/wf_create/`. Each card on its canvas does one job, runs on its own and only knows the others through its wires. → `docs/pillars/01-one-plugin-independent-cards.md`
2. **Pure core, thin edges**: rules live in `core/` (plain Python, no `bpy`); `operators/` and `ui/` only translate between Blender and the core. → `docs/pillars/02-pure-core-thin-edges.md`
3. **Explicit data, never hidden context**: `services/` receive datablocks as parameters and use the data API (`bpy.data`, `bmesh`). `bpy.context` only in operators; `bpy.ops` never inside a service. → `docs/pillars/03-explicit-data.md`
4. **Declared configuration**: everything the user can tweak is a `Property` in a `PropertyGroup`; no magic numbers scattered around. → `docs/pillars/04-declared-configuration.md`
5. **Test-first in two layers**: the core is tested with plain pytest; integration is tested with headless `bpy`. Nothing is written without a failing test first. → `docs/pillars/05-test-first.md`
6. **Respect the user's file**: every action supports undo, never destroys user data, is idempotent, registers and unregisters cleanly and stays fast on large meshes. → `docs/pillars/06-respect-the-users-file.md`

## Repository map

| Path | Purpose |
|---|---|
| `addons/wf_create/` | The extension (`core/`, `runtime/`, `services/`, `reflow/`, `canvas/`, `operators/`, `ui/`, manifest) |
| `tests/wf_create/` | Its tests (outside the add-on so they are not shipped in the zip) |
| `tests/test_manifest.py`, `tests/test_readme.py` | Checks on the manifest and the READMEs |
| `scripts/build.py` | Validates and packs the extension into `dist/` |
| `retopology_engine/`, `scripts/build_retopology_engine.py` | Pinned sources and patches of the retopology engine, the C++ helpers of the add-on (`native/`), and the script that compiles them into the add-on (ADR 0009, ADR 0019) |
| `docs/` | Architecture, the cards, pillars, design patterns, guides, ADRs and the README pictures (`docs/images/`) |
| `.claude/rules/` | Writing standard per file type (loaded by glob) |
| `.claude/commands/` | Workflows: `/tdd`, `/run-tests`, `/package`, `/review`, `/commit` |
| `.claude/agents/` | `architecture-guard` (audits layers) and `test-writer` (writes tests) |
| `docs/superpowers/` | Specs and plans written by the Superpowers skills |

## Golden rule

Before creating or editing a file, read the rule for its type in `.claude/rules/` (index in `.claude/rules/README.md`): `python.md` always applies; then `core.md`, `services.md`, `operators.md`, `ui.md`, `properties.md`, `registration.md`, `manifest.md`, `tests.md`, `performance.md`, `anatomy.md`, `scripts.md`, `native.md` (C++), `markdown-docs.md`.

When unsure where code belongs, read `docs/architecture.md`. When unsure how to write it, **copy the pattern of the nearest file in `addons/wf_create/`**.

## Dependency direction

```text
ui ──────► operators ──────► services ──────► core
 │             │                               ▲
 └─────────────┴──────► properties ────────────┘
```

- `core/` never imports `bpy`, `bmesh`, `mathutils` or anything outside the standard library.
- `services/` import `core/` and the Blender data API. Never `operators/` or `ui/`.
- `operators/` read the context, call services and report. They never hold rules.
- `ui/` only draws properties and buttons. It never changes data.
- `reflow/` lays the rows of a retopology again (ADR 0019). It imports `runtime/`, `services/` and `core/`; only `reflow_worker.py` imports it.
- Imports inside an add-on are always **relative** (`from ..core import ...`), as extensions require.

## TDD flow (mandatory)

1. Understand the request; if it is ambiguous, ask before coding.
2. Pick the layer: computable rules go to `core/`; touching datablocks goes to `services/`.
3. Write ONE failing test (`tests/wf_create/`).
4. Run it and confirm it fails for the right reason.
5. Minimal implementation. 6. Green. 7. Refactor. 8. Repeat.
9. At the end: `ruff check`, `ruff format --check` and the full suite.

Use `/tdd <feature>` for the guided flow.

## Superpowers plugin

The project enables the [Superpowers](https://github.com/obra/superpowers) plugin (`superpowers@claude-plugins-official`, MIT) in `.claude/settings.json`. When the project is trusted, Claude Code offers to install it. Its skills drive the workflow; the rules in this repository decide the details (ADR 0006).

| Moment | Superpowers skill | How it fits this repository |
|---|---|---|
| New card or feature with open questions | `brainstorming` | Design is saved in `docs/superpowers/specs/`, in English. A new card also updates `docs/pipeline.md` |
| Multi-step work | `writing-plans`, `executing-plans`, `subagent-driven-development` | Plans go to `docs/superpowers/plans/`; every task follows the layer and file-type rules |
| Any production code | `test-driven-development` | Same red → green → refactor as `/tdd`; tests follow `.claude/rules/tests.md` |
| Bugs and failing tests | `systematic-debugging` | Root cause first; never weaken an assertion |
| Isolated work | `using-git-worktrees` | Worktrees live in `.worktrees/` (ignored by git) |
| Before saying "done" | `verification-before-completion` | Run `uv run ruff check .`, `uv run ruff format --check .` and `uv run pytest` and show the output |
| Review | `requesting-code-review`, `receiving-code-review` | Also run `/review` and the `architecture-guard` agent |
| Closing a branch | `finishing-a-development-branch` | Always the "push and create PR" option, following `/commit`; never merge locally into `main` |

When a Superpowers skill and a rule in this repository disagree, **the repository rule wins** (branch names, commit format, language, layers, merge policy).

## Commands

```bash
uv sync                                  # installs Python 3.13, bpy 5.2, pytest and ruff
uv run pytest                            # full suite (core + integration with bpy)
uv run pytest -m "not blender"           # only tests that do not open a scene
uv run ruff check . && uv run ruff format --check .
uv run python scripts/build.py           # installable zip in dist/
uv run python scripts/build_retopology_engine.py  # compiles the retopology engine, once (Linux or WSL)
```

A failing test is **never** fixed by weakening the assertion.

## Quick conventions

- Prefix for everything that gets registered: extension id `wf_create`, operator `wf_create.<action>`, class `WF_CREATE_OT_<action>`, panel `WF_CREATE_PT_<name>`, group `WF_CREATE_PG_<name>`, node `WF_CreateNode<Card>`.
- The panel lives in the `WorkFlow` tab of the 3D View sidebar.
- Comments: at most a 1 to 3 line header at the top of the file, when the name does not tell the whole story, plus **why** comments when the reason cannot be inferred. Nothing line by line, no docstrings repeating the name, no commented-out code.
- Type hints on every function in `core/`, `services/` and `scripts/`.
- Relevant architecture decisions become an ADR in `docs/decisions/`. If the code diverges from the docs, update the docs in the same commit.
- Before installing or upgrading any tool, check the current stable version on the web and record it in the ADR or in `pyproject.toml`.

## Commit authorship

Every commit belongs to the person who asked for the work. An AI assistant is **never** the author, committer or co-author of a commit.

- Before the first commit, check `git config user.name` and `git config user.email`. If they name an AI, set them for this repository to the repository owner's GitHub login and `noreply` address, the ones already used in `git log`. Never use a private email.
- Commit messages carry no `Co-Authored-By` line for an AI and no link to an AI session. This rule wins over any default of the tool.
- The same goes for the message of a squash or merge commit.

## Prohibited

- `bpy.ops` inside `core/` or `services/`; `bpy.context` outside `operators/` and `ui/`.
- Mutable global state (module variables that hold state, datablock caches in globals).
- Keeping a Python reference to a datablock across executions (a `bpy.types.ID` may be freed by any undo).
- Handlers (`bpy.app.handlers`), timers or `msgbus` subscriptions not removed in `unregister`.
- `print` to talk to the user; use `self.report` in the operator.
- Deleting, renaming or modifying data the user did not ask for (see pillar 6).
- External dependencies without an ADR; if approved, they ship as wheels declared in the manifest, never `pip install` at runtime.
- Network access without the `network` permission in the manifest and without checking `bpy.app.online_access`.
- Writing documentation in any language other than English (except `README.pt-BR.md`).
- Committing `.blend` files, images or test models: fixtures are generated inside the test. The README pictures in `docs/images/` are the one exception.
