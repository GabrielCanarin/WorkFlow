---
description: Scaffolds a new stage (extension) in addons/
argument-hint: "<stage_name_in_snake_case>"
---

Create a new stage named: **$ARGUMENTS**

Prerequisites: an English, `snake_case`, short name describing what the stage delivers (e.g. `blockout`, `retopology`, `export`). The id will be `wf_$ARGUMENTS`. If `addons/wf_$ARGUMENTS/` already exists, stop and say so.

Steps (follow `.claude/rules/stages.md`; `addons/wf_reference/` is the living reference):

1. Check `docs/pipeline.md` for the stage's position, what it receives and what it delivers. If it is not there, ask the user and update the document first.
2. Create the `addons/wf_$ARGUMENTS/` and `tests/wf_$ARGUMENTS/` trees exactly as in the rule's anatomy.
3. Write `blender_manifest.toml` from the template in `.claude/rules/manifest.md`.
4. Write `core/contract.py` with the shared keys (`STAGE_KEY`, `SOURCE_IMAGE_KEY`), the stage's `STAGE` and `COLLECTION_NAME`.
5. Run `uv run pytest tests/test_manifests.py tests/test_contract.py` and confirm green.
6. Ask the user for the stage's first behaviors, if they are not clear yet.
7. Build each behavior through the `/tdd` flow: core first, then service, operator and panel.
8. Update `README.md`, `README.pt-BR.md` and `docs/pipeline.md` (stage status).
9. Run `uv run ruff check .`, `uv run ruff format --check .`, `uv run pytest` and `uv run python scripts/build.py wf_$ARGUMENTS`.

Final checklist:
- [ ] No import from another stage
- [ ] Output marked with the contract and tested
- [ ] Suite and lint green; zip built
