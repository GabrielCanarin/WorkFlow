# Rules per file type

One rule per file type in the repository. Each one states **where the file lives, what it is called, what it must contain, what it must never contain** and the checklist before it is done. Rules with `paths` in their frontmatter load automatically when a file of that type is touched; when in doubt, read them here.

**Read the rule for a file type before creating or changing a file of that type.** It is not a suggestion: it is the repository's writing standard.

## Add-on (`addons/wf_create/`)

| Rule | File | Layer |
|---|---|---|
| `python.md` | every `*.py` | style, naming, types, comments, imports |
| `core.md` | `core/*.py` | pure rules, no Blender |
| `services.md` | `services/*.py` | datablock operations through the data API |
| `operators.md` | `operators/*.py` | user action: context → service → report |
| `ui.md` | `ui/*.py` | panels and menus, drawing only |
| `properties.md` | `properties.py`, `preferences.py` | declared configuration |
| `registration.md` | `__init__.py` | register/unregister |
| `manifest.md` | `blender_manifest.toml` | identity, version, permissions |
| `performance.md` | `services/*.py`, `core/*.py` | large meshes, loops, numpy |
| `anatomy.md` | `addons/**` | folders of the add-on and the marks it leaves on its meshes |

`reflow/` has no rule of its own: it follows `python.md`, `services.md` and `performance.md`.

## Support

| Rule | File |
|---|---|
| `tests.md` | `tests/**/*.py` |
| `scripts.md` | `scripts/*.py` |
| `native.md` | `retopology_engine/native/**` |
| `markdown-docs.md` | `**/*.md` |

## File header

One to three comment lines at the top saying **what the file is and what it is for**, when the name does not tell the whole story. Living example: `addons/wf_create/core/scale.py`.

```python
# The scale that brings an imported mesh to the height typed on the 3D card.
```

| | Types |
|---|---|
| **Required** | services, scripts, `core/` modules with non-obvious math |
| **Optional** | operators, panels, property groups, `__init__.py` and tests with obvious names |

Apart from the header and the **why** comment (a Blender bug workaround with a link, a counterintuitive decision), **no comments are written**. No docstrings either: the function name, its types and its test say what it does. The text users see goes in `bl_description` and in the properties' `description=`.

## Universal checklist

Applies to every file. Each rule's checklist only adds what is specific to it.

- [ ] Test written first and seen failing on the assertion, not on an import error
- [ ] Dependencies follow `ui → operators → services → core`; `core/` has no Blender; only `reflow_worker.py` imports `reflow/`
- [ ] Relative imports inside the add-on
- [ ] Header where the table requires it; no comment repeating the code; no commented-out code
- [ ] Simplest solution for today's problem, without speculative abstraction or dead code
- [ ] Everything in English, following the `wf_create` / `WF_CREATE_` prefixes
- [ ] `uv run ruff check .`, `uv run ruff format --check .` and `uv run pytest` green

## Creating a new rule

A new file type needs a rule before it becomes a de facto standard. Copy the format of any rule in this folder (`paths` frontmatter, Required standard, Canonical example, Prohibited, Checklist) and add the row to the table above.
