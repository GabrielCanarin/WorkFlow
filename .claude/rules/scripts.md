---
paths:
  - "scripts/**/*.py"
---

# Rule: Scripts

| | |
|---|---|
| **Where** | `scripts/` |
| **Name** | a verb: `build.py` |
| **Header** | required: what it does and what it needs to run |

## Required standard

- Run with `uv run python scripts/<name>.py` from the repository root.
- `argparse` for arguments, with `help` on each one.
- Paths from `ROOT = Path(__file__).resolve().parents[1]`, never from the current directory.
- Fail with `sys.exit("<message saying what to do>")` and a non-zero code.
- `subprocess.run(..., check=True)` with an argument list, never `shell=True`.
- Small functions and a `main()` guarded by `if __name__ == "__main__":`.

## Prohibited

- Installing packages, downloading files or changing the user's Blender configuration. The one exception is `build_retopology_engine.py`, which fetches the pinned sources it compiles (ADR 0009).
- A script that only works on one operating system without saying so in its header.
