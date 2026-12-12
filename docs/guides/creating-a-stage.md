# Creating a stage

The `/new-stage <name>` command walks the AI through this. Here is the reasoning behind each step.

## 1. Define input and output

Before any code, fill in the stage's row in `docs/pipeline.md`: what it receives (which `wf_stage`), what it delivers and into which collection. If the answer does not fit in one row, it is probably two stages.

## 2. Create the structure

Copy the anatomy from `.claude/rules/stages.md`. The id is `wf_<name>`, the same as the folder name. Run `uv run pytest tests/test_manifests.py tests/test_contract.py`: the collection policies already validate the new stage.

## 3. Core first

List the stage's decisions ("which texture size?", "which faces are bad triangles?") and write each one as a pure function in `core/`, one per TDD cycle.

## 4. Service

Write the functions that read the input datablocks, call the core and write the result, always taking everything as parameters and marking the output with the contract.

## 5. Operator and configuration

Declare in `properties.py` what the user can tweak. The operator reads those properties, calls the service and reports. Test it through `bpy.ops.wf_<name>.<action>`, including errors and a second run.

## 6. Panel

One panel in the `WorkFlow` tab with the properties and the button. No logic in `draw`.

## 7. Wrap up

- `uv run ruff check . && uv run ruff format --check . && uv run pytest`
- `uv run python scripts/build.py wf_<name>` and a manual test in Blender
- Status updated in `docs/pipeline.md`, `README.md` and `README.pt-BR.md`
- `/review` and `/commit`
