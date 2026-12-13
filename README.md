# WorkFlow.

**English** | [Português](README.pt-BR.md)

A collection of [Blender](https://www.blender.org/) add-ons that take an **image** to an **engine-ready asset**, with **one plugin per stage** of the process.

Each stage is an independent Blender extension: install only the ones you need, or all of them for the full flow. The repository is also a rule base for building add-ons with AI: layered architecture, test-first, linting and conventions that the assistant (Claude Code, or any tool that reads `AGENTS.md`) follows on its own.

## Stages

| # | Extension | What it does | Status |
|---|---|---|---|
| 1 | `wf_reference` | Loads an image as a sized reference (front, side or top), hidden from renders | Ready |
| 2 | `wf_create` | Turns the reference image into a textured 3D model with a local AI engine | In progress |
| 3 | Cleanup and retopology | Optimized mesh | Planned |
| 4 | UV and textures | Mapping and materials | Planned |
| 5 | Export | Engine-ready asset | Planned |

Stages only talk through the `.blend` file, via a data contract described in `docs/pipeline.md`.

## Principles

1. **One stage, one extension**: installed and versioned separately.
2. **Pure core, thin edges**: rules in testable plain Python; thin operators and panels.
3. **Explicit data**: no hidden context and no `bpy.ops` inside the logic.
4. **Declared configuration**: everything the user tweaks is a property, saved in the `.blend`.
5. **Test-first in two layers**: core without Blender and integration with headless `bpy`.
6. **Respect the user's file**: undo, non-destructive, idempotent, fast.

Details in `docs/architecture.md` and `docs/pillars/`.

## Requirements

- Blender **5.2 LTS** or newer, to use the extensions.
- For development: [uv](https://docs.astral.sh/uv/) and Git. An installed Blender is not needed to test or package.

## Getting started

```bash
uv sync                         # Python 3.13, bpy 5.2, pytest, ruff
uv run pytest                   # full suite
uv run ruff check . && uv run ruff format --check .
uv run python scripts/build.py  # builds the zips in dist/
```

Install in Blender: **Edit → Preferences → Get Extensions → ▾ menu → Install from Disk** and pick `dist/wf_<stage>-<version>.zip`. The panel shows up in the **WorkFlow** tab of the 3D View sidebar (`N` key).

Full guide: `docs/guides/getting-started.md`.

## Structure

| Path | Purpose |
|---|---|
| `addons/wf_<stage>/` | One extension per stage (`core/`, `services/`, `operators/`, `ui/`, `properties.py`, manifest) |
| `tests/` | Tests per stage and collection-wide policies |
| `scripts/build.py` | Validates and packages the extensions |
| `docs/` | Architecture, pipeline, pillars, design patterns, guides and ADRs |
| `.claude/` | Rules per file type, commands, subagents and assistant permissions |
| `CLAUDE.md`, `AGENTS.md` | Entry point for AI assistants |

## Developing with AI

`CLAUDE.md` guides the assistant; the rules in `.claude/rules/` load automatically per file type. The project also enables the [Superpowers](https://github.com/obra/superpowers) plugin (brainstorming, plans, TDD, systematic debugging and code review); Claude Code offers to install it when you trust the folder.

| Command | What it does |
|---|---|
| `/new-stage <name>` | Full scaffold of a new stage |
| `/tdd <feature>` | Red test → green → refactor cycle |
| `/run-tests` | Lint and suite with a failure report |
| `/package [wf_<stage>]` | Tests, validates and builds the zips |
| `/review` | Reviews the diff against the rules |
| `/commit <Branch>` | Branch, commit and pull request |

## Contributing

The project is open: anyone can fork it, change it and send improvements through pull requests, following the rules in `CLAUDE.md`. Code and documentation are written in English. Suggestions and bugs can be opened as *Issues*.

## License

This project is distributed under the **GNU General Public License v3.0 or later (GPL-3.0-or-later)**. See the [LICENSE](LICENSE) file.

In short: anyone can use, copy, study, modify and redistribute the code, including in forks, as long as the distributed versions remain open under the same license.
