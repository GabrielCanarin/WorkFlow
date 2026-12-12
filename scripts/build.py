# Validates and packs each add-on into an installable extension zip under dist/.
# Uses the extension CLI bundled with the bpy wheel, so no Blender install is needed.
import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADDONS_DIR = ROOT / "addons"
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


def all_addon_ids() -> list[str]:
    return sorted(manifest.parent.name for manifest in ADDONS_DIR.glob("*/blender_manifest.toml"))


def build(cli: Path, addon_dir: Path) -> None:
    subprocess.run([sys.executable, cli, "validate", addon_dir], check=True)
    subprocess.run(
        [sys.executable, cli, "build", "--source-dir", addon_dir, "--output-dir", DIST_DIR],
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build WorkFlow add-ons into extension zips.")
    parser.add_argument("addons", nargs="*", help="add-on ids to build (default: all)")
    addon_ids = parser.parse_args().addons or all_addon_ids()

    unknown = [addon_id for addon_id in addon_ids if addon_id not in all_addon_ids()]
    if unknown:
        sys.exit(f"Unknown add-on: {', '.join(unknown)}")

    cli = extension_cli()
    DIST_DIR.mkdir(exist_ok=True)
    for addon_id in addon_ids:
        build(cli, ADDONS_DIR / addon_id)


if __name__ == "__main__":
    main()
