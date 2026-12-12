---
paths:
  - "**/*.py"
---

# Rule: Python (general)

Applies to every `.py`. The layer rules complement this one.

## Required standard

- **Python 3.13** (what Blender 5.2 ships). Use what the version offers: `match`, `dataclass(frozen=True)`, `enum`, `pathlib`, `X | None`, built-in generics (`list[str]`).
- Formatting and linting belong to **ruff** (`pyproject.toml`). Do not argue about style ruff settles; run `uv run ruff format .`.
- PEP 8 naming: `snake_case` for functions, variables and modules; `PascalCase` for classes; `UPPER_SNAKE` for constants. Exception: classes registered in Blender follow `WF_<STAGE>_<TYPE>_<name>` (see `operators.md`, `ui.md`, `properties.md`).
- Full names, no abbreviations: `reference`, not `ref`; `collection`, not `col`; `context`, not `ctx`. Accepted exception: `obj` in a short loop over objects.
- Type hints on every signature in `core/`, `services/` and `scripts/`. In operators and panels, type `context: bpy.types.Context` and the return value.
- Small functions, one responsibility, early returns instead of nested `if`.
- Expected errors become specific exceptions (`ValueError`, a domain exception) with a message that shows the received value. Never a silent `except Exception:`.
- Imports: standard library → third party (`bpy`, `bmesh`, `mathutils`, `numpy`) → add-on relative imports. Inside `addons/` they are **always relative** (`from ..core.framing import place`).
- Immutable domain values are `@dataclass(frozen=True)`; fixed sets of options are `Enum`.
- Code, identifiers, comments and user-facing strings in **English**.

## Comments

- At most a 1 to 3 line header at the top of the file (table in `.claude/rules/README.md`).
- A **why** comment only when the reason cannot be inferred. Blender bug: link to the report.
- Prohibited: line-by-line comments, docstrings that repeat the name, `# TODO` without an issue, commented-out code.

## Canonical example

```python
@dataclass(frozen=True)
class PixelSize:
    width: int
    height: int

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"Image size must be positive, got {self.width}x{self.height}.")

    @property
    def aspect(self) -> float:
        return self.width / self.height
```

## Prohibited

- Mutable global state (a module-level list, dict or object that changes at runtime).
- `import *`, absolute imports of the add-on's own package (`from wf_reference.core ...` inside `addons/`).
- `print` as the user interface.
- `os.path` where `pathlib` works.
- Dependencies beyond the standard library and Blender without an ADR.

## Checklist

- [ ] `ruff check` and `ruff format --check` clean
- [ ] Types on the required signatures
- [ ] No comments beyond the header and why comments
