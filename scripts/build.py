# Validates the add-on and packs it into an installable extension zip under dist/.
# Uses the extension CLI bundled with the bpy wheel, so no Blender install is needed. The retopology
# engine goes in only if scripts/build_retopology_engine.py built it before.
import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADDON_DIR = ROOT / "addons" / "wf_create"
DIST_DIR = ROOT / "dist"
ENGINE_DIR = ADDON_DIR / "quad_engine" / "bin"
ENGINE_FILES = {
    "windows-x64": (
        "quadwild.exe",
        "quad_from_patches.exe",
        "geometry.dll",
        "voxels.dll",
        "reflow.dll",
    ),
    "linux-x64": ("quadwild", "quad_from_patches", "geometry.so", "voxels.so", "reflow.so"),
}
CLI_PATTERN = "*/scripts/addons_core/bl_pkg/cli/blender_ext.py"


def extension_cli() -> Path:
    spec = importlib.util.find_spec("bpy")
    if spec is None or spec.origin is None:
        sys.exit("bpy is not installed: run `uv sync` first.")

    matches = sorted(Path(spec.origin).parent.glob(CLI_PATTERN))
    if not matches:
        sys.exit("Extension CLI not found inside the bpy package.")
    return matches[-1]


def engine_platforms() -> list[str]:
    return [
        platform
        for platform, files in ENGINE_FILES.items()
        if all((ENGINE_DIR / platform / file).is_file() for file in files)
        and (ENGINE_DIR / platform / "licenses").is_dir()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Builds the installable zip.")
    parser.add_argument(
        "--require-engine",
        action="store_true",
        help="stop when the retopology engine is missing for any platform",
    )
    require_engine = parser.parse_args().require_engine
    platforms = engine_platforms()
    print(f"Retopology engine in this build: {', '.join(platforms) or 'none'}", flush=True)
    if require_engine and len(platforms) < len(ENGINE_FILES):
        sys.exit("Build the engine for every platform first: see retopology_engine/README.md.")

    cli = extension_cli()
    DIST_DIR.mkdir(exist_ok=True)
    subprocess.run([sys.executable, cli, "validate", ADDON_DIR], check=True)
    subprocess.run(
        [sys.executable, cli, "build", "--source-dir", ADDON_DIR, "--output-dir", DIST_DIR],
        check=True,
    )


if __name__ == "__main__":
    main()
