import hashlib

import pytest

import build
import build_retopology_engine as engine_build

CONTENT = b"the pinned archive"
SHA256 = hashlib.sha256(CONTENT).hexdigest()


def test_download_skips_the_mirrors_that_fail(file_server):
    mirrors = [
        file_server.base + "/missing",
        file_server.add("/changed", b"something else"),
        file_server.add("/cut", CONTENT, missing=5),
        file_server.add("/good", CONTENT),
    ]

    assert engine_build.download(mirrors, SHA256) == CONTENT


def test_download_without_a_good_mirror_stops(file_server):
    with pytest.raises(SystemExit, match="/changed"):
        engine_build.download([file_server.add("/changed", b"something else")], SHA256)


def test_missing_tools_are_named(monkeypatch):
    monkeypatch.setattr(
        engine_build.shutil, "which", lambda tool: None if tool == "ninja" else tool
    )

    with pytest.raises(SystemExit, match=r"again: ninja\."):
        engine_build.check_tools(("git", "ninja"))


def test_machines_that_cannot_build_are_told_what_to_do(monkeypatch):
    monkeypatch.setattr(engine_build.platform, "system", lambda: "Windows")

    with pytest.raises(SystemExit, match="WSL"):
        engine_build.check_machine()


def test_both_platforms_get_the_same_files():
    linux, windows = ({name.partition(".")[0] for name in f} for f in build.ENGINE_FILES.values())

    assert linux == windows == {*engine_build.PROGRAMS, *engine_build.LIBRARIES}


def test_every_patch_belongs_to_a_source():
    named = {source["patch"] for source in engine_build.read_sources() if "patch" in source}

    assert named == {path.name for path in (engine_build.ENGINE_DIR / "patches").iterdir()}


def test_licenses_of_every_source_are_installed(tmp_path):
    tree = tmp_path / "tree"
    sources = engine_build.read_sources()
    for source in sources:
        for name in source["licenses"]:
            path = tree / source["path"] / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(source["name"])

    windows = engine_build.PLATFORMS["windows-x64"]
    engine_build.install_licenses(tree, tmp_path / "licenses", windows)

    installed = {path.name for path in (tmp_path / "licenses").iterdir()}
    assert installed == {*(source["name"] for source in sources), "mingw-w64"}


def test_engine_platforms_counts_only_complete_ones(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "ENGINE_DIR", tmp_path)
    for name in (*build.ENGINE_FILES["linux-x64"], "licenses/quadwild-bimdf/LICENSE"):
        path = tmp_path / "linux-x64" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    (tmp_path / "windows-x64").mkdir()
    (tmp_path / "windows-x64" / "quadwild.exe").touch()

    assert build.engine_platforms() == ["linux-x64"]
