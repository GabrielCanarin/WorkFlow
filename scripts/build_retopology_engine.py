# Downloads the pinned sources of the retopology engine, patches and compiles them, and puts the
# programs and the libraries in the add-on, for Linux and for Windows x64. Runs on Linux x64 alone
# (on Windows, inside WSL). Needs git, CMake, Ninja and GCC 11 or newer, and for Windows also the
# posix flavour of mingw-w64 (g++-mingw-w64-x86-64-posix). ADR 0009.
import argparse
import hashlib
import http.client
import platform
import shutil
import subprocess
import sys
import tarfile
import tomllib
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = ROOT / "retopology_engine"
BIN_DIR = ROOT / "addons" / "wf_create" / "quad_engine" / "bin"
PROGRAMS = ("quadwild", "quad_from_patches")
LIBRARIES = ("geometry", "voxels", "reflow")
DOWNLOAD_TIMEOUT = 60
CMAKE_OPTIONS = ("-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release")
PROGRAM_OPTIONS = (
    "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
    "-DSATSUMA_ENABLE_BLOSSOM5=OFF",
    "-DQUADRETOPOLOGY_WITH_GUROBI=OFF",
)


@dataclass(frozen=True)
class Platform:
    program: str
    library: str
    strip: str
    tools: tuple[str, ...]
    # What the programs carry inside, so that they need nothing installed.
    linked: str
    toolchain: Path | None = None
    # Licenses of what the compiler itself puts in.
    licenses: Path | None = None


PLATFORMS = {
    "linux-x64": Platform(
        program="",
        library=".so",
        strip="strip",
        tools=("git", "cmake", "ninja", "strip"),
        linked="-static-libstdc++ -static-libgcc",
    ),
    "windows-x64": Platform(
        program=".exe",
        library=".dll",
        strip="x86_64-w64-mingw32-strip",
        tools=("git", "cmake", "ninja", "x86_64-w64-mingw32-g++-posix"),
        linked="-static",
        toolchain=ENGINE_DIR / "windows" / "toolchain.cmake",
        licenses=ENGINE_DIR / "windows" / "licenses",
    ),
}


def check_machine() -> None:
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        sys.exit("The engine is built on Linux x64 alone: on Windows, run this inside WSL.")


def check_tools(tools: Iterable[str]) -> None:
    missing = [tool for tool in tools if shutil.which(tool) is None]
    if missing:
        sys.exit(f"Install these tools and run again: {', '.join(missing)}.")


def read_sources() -> list[dict]:
    return tomllib.loads((ENGINE_DIR / "sources.toml").read_text(encoding="utf-8"))["source"]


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
        except (OSError, http.client.HTTPException) as error:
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
    for source in read_sources():
        folder = tree / source["path"]
        folder.mkdir(parents=True, exist_ok=True)
        print(f"Fetching {source['name']}", flush=True)
        if "git" in source:
            fetch_git(source, folder)
        else:
            fetch_archive(source, folder)
        if "patch" in source:
            git(folder, "apply", str(ENGINE_DIR / "patches" / source["patch"]))


def fetched(work: Path) -> Path:
    tree = work / "source"
    if tree.exists():
        print(f"Using the sources already in {tree}; delete the folder to fetch them again.")
        return tree
    partial = work / "source.partial"
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    prepare(partial)
    return partial.rename(tree)


def compile_targets(source: Path, build: Path, targets: Iterable[str], options: list[str]) -> None:
    subprocess.run(["cmake", "-S", source, "-B", build, *CMAKE_OPTIONS, *options], check=True)
    # -k 0 lists every error of a broken build at once, instead of stopping at the first.
    subprocess.run(
        ["cmake", "--build", build, "--target", *targets, "--", "-k", "0"],
        check=True,
    )


def compiled(tree: Path, build: Path, made_for: Platform) -> list[Path]:
    given = [f"-DCMAKE_TOOLCHAIN_FILE={made_for.toolchain}"] if made_for.toolchain else []
    linked = f"-DCMAKE_EXE_LINKER_FLAGS={made_for.linked}"
    programs, libraries = build / "programs", build / "native"
    compile_targets(tree, programs, PROGRAMS, [*given, *PROGRAM_OPTIONS, linked])
    compile_targets(ENGINE_DIR / "native", libraries, LIBRARIES, [*given, f"-DSOURCES={tree}"])
    return [
        *(programs / "Build" / "bin" / f"{name}{made_for.program}" for name in PROGRAMS),
        *(libraries / "bin" / f"{name}{made_for.library}" for name in LIBRARIES),
    ]


def install_licenses(tree: Path, target: Path, made_for: Platform) -> None:
    shutil.rmtree(target, ignore_errors=True)
    for source in read_sources():
        for name in source["licenses"]:
            copy = target / source["name"] / name
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(tree / source["path"] / name, copy)
    if made_for.licenses:
        shutil.copytree(made_for.licenses, target, dirs_exist_ok=True)


def install(tree: Path, files: list[Path], name: str) -> None:
    target, made_for = BIN_DIR / name, PLATFORMS[name]
    target.mkdir(parents=True, exist_ok=True)
    for file in files:
        # A file that is in use keeps its content: the new one takes its place whole.
        partial = target / f"{file.name}.partial"
        subprocess.run([made_for.strip, "-o", partial, file], check=True)
        partial.replace(target / file.name)
    install_licenses(tree, target / "licenses", made_for)
    print(f"Programs and libraries ready in {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Builds the retopology engine.")
    parser.add_argument(
        "--platform",
        action="append",
        choices=PLATFORMS,
        help="platform to build for, once for each one (default: linux-x64)",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=ROOT / "build" / "retopology_engine",
        help="folder for the sources and the compiled files",
    )
    arguments = parser.parse_args()
    names, work = arguments.platform or ["linux-x64"], arguments.work_dir.resolve()
    check_machine()
    check_tools(dict.fromkeys(tool for name in names for tool in PLATFORMS[name].tools))
    tree = fetched(work)
    for name in names:
        install(tree, compiled(tree, work / name, PLATFORMS[name]), name)


if __name__ == "__main__":
    main()
