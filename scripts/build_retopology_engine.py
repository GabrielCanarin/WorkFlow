# Downloads the pinned sources of the retopology engine, patches and compiles them, and puts the
# programs in the add-on. Needs git, CMake, Ninja and a C++20 compiler (on Windows, run it from a
# Visual Studio developer prompt). ADR 0009.
import argparse
import hashlib
import platform
import shutil
import subprocess
import sys
import tarfile
import tomllib
import urllib.error
import urllib.request
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = ROOT / "retopology_engine"
BIN_DIR = ROOT / "addons" / "wf_create" / "quad_engine" / "bin"
PROGRAMS = ("quadwild", "quad_from_patches")
PLATFORMS = {("Windows", "AMD64"): "windows-x64", ("Linux", "x86_64"): "linux-x64"}
DOWNLOAD_TIMEOUT = 60
CMAKE_OPTIONS = (
    "-DCMAKE_BUILD_TYPE=Release",
    "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
    "-DSATSUMA_ENABLE_BLOSSOM5=OFF",
    "-DQUADRETOPOLOGY_WITH_GUROBI=OFF",
)


def platform_name() -> str:
    machine = (platform.system(), platform.machine())
    if machine not in PLATFORMS:
        sys.exit(
            f"The engine is not built for {machine[0]} {machine[1]}: use Windows or Linux x64."
        )
    return PLATFORMS[machine]


def git(folder: Path, *arguments: str) -> None:
    subprocess.run(["git", "-c", "core.autocrlf=false", *arguments], cwd=folder, check=True)


def fetch_git(source: dict[str, str], folder: Path) -> None:
    git(folder, "init", "--quiet")
    git(folder, "fetch", "--quiet", "--depth", "1", source["git"], source["commit"])
    git(folder, "checkout", "--quiet", "--force", "FETCH_HEAD")


def download(urls: list[str], sha256: str) -> bytes:
    for url in urls:
        try:
            with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT) as response:
                content = response.read()
        except urllib.error.URLError as error:
            print(f"{url}: {error}")
            continue
        if hashlib.sha256(content).hexdigest() == sha256:
            return content
        print(f"{url}: unexpected content")
    sys.exit(f"No mirror served the expected file: {', '.join(urls)}")


def fetch_archive(source: dict, folder: Path) -> None:
    content = download(source["archives"], source["sha256"])
    unpacked = folder / "_unpacked"
    with tarfile.open(fileobj=BytesIO(content)) as archive:
        archive.extractall(unpacked, filter="data")
    (top,) = unpacked.iterdir()
    for item in top.iterdir():
        item.rename(folder / item.name)
    shutil.rmtree(unpacked)


def prepare(tree: Path) -> None:
    sources = tomllib.loads((ENGINE_DIR / "sources.toml").read_text(encoding="utf-8"))["source"]
    for source in sources:
        folder = tree / source["path"]
        folder.mkdir(parents=True, exist_ok=True)
        print(f"Fetching {source['name']}", flush=True)
        if "git" in source:
            fetch_git(source, folder)
        else:
            fetch_archive(source, folder)
        if "patch" in source:
            git(folder, "apply", str(ENGINE_DIR / "patches" / source["patch"]))


def compile_programs(tree: Path, build: Path) -> None:
    options = [*CMAKE_OPTIONS]
    if platform.system() == "Linux":
        options.append("-DCMAKE_EXE_LINKER_FLAGS=-static-libstdc++ -static-libgcc")
    subprocess.run(["cmake", "-S", tree, "-B", build, "-G", "Ninja", *options], check=True)
    # -k 0 lists every error of a broken build at once, instead of stopping at the first.
    subprocess.run(
        ["cmake", "--build", build, "--target", *PROGRAMS, "--", "-k", "0"],
        check=True,
    )


def install(build: Path) -> None:
    suffix = ".exe" if platform.system() == "Windows" else ""
    target = BIN_DIR / platform_name()
    target.mkdir(parents=True, exist_ok=True)
    for program in PROGRAMS:
        built = build / "Build" / "bin" / f"{program}{suffix}"
        if platform.system() == "Linux":
            subprocess.run(["strip", built], check=True)
        shutil.copy2(built, target / built.name)
    print(f"Programs ready in {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Builds the retopology engine.")
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=ROOT / "build" / "retopology_engine",
        help="folder for the sources and the compiled files",
    )
    work = parser.parse_args().work_dir.resolve()
    platform_name()
    tree = work / "source"
    if tree.exists():
        print(f"Using the sources already in {tree}; delete the folder to fetch them again.")
    else:
        partial = work / "source.partial"
        shutil.rmtree(partial, ignore_errors=True)
        partial.mkdir(parents=True)
        prepare(partial)
        partial.rename(tree)
    compile_programs(tree, work / "objects")
    install(work / "objects")


if __name__ == "__main__":
    main()
