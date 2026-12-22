# Validates the add-on and packs it into an installable extension zip under dist/.
# Uses the extension CLI bundled with the bpy wheel, so no Blender install is needed.
import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADDON_DIR = ROOT / "addons" / "wf_create"
DIST_DIR = ROOT / "dist"
CLI_PATTERN = "*/scripts/addons_core/bl_pkg/cli/blender_ext.py"


def extension_cli() -> Path:
    spec = importlib.util.find_spec("bpy")
    if spec is None or spec.origin is None:
        sys.exit("bpy is not installed: run `uv sync` first.")

    matches = sorted(Path(spec.origin).parent.glob(CLI_PATTERN))
    if not matches:
        sys.exit("Extension CLI not found inside the bpy package.")
    return matches[-1]


def main() -> None:
    cli = extension_cli()
    DIST_DIR.mkdir(exist_ok=True)
    subprocess.run([sys.executable, cli, "validate", ADDON_DIR], check=True)
    subprocess.run(
        [sys.executable, cli, "build", "--source-dir", ADDON_DIR, "--output-dir", DIST_DIR],
        check=True,
    )


if __name__ == "__main__":
    main()
