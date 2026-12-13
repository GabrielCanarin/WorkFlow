import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from wf_create.core.manifest import RemoteFile, Tier
from wf_create.core.profiles import Profile
from wf_create.runtime import discover
from wf_create.runtime.discover import known_roots, scan, still_valid
from wf_create.runtime.fetch import DownloadCancelled

DATA = b"model-weights" * 100


def wanted(file_id: str = "vae", name: str = "vae.safetensors", data: bytes = DATA) -> RemoteFile:
    return RemoteFile(
        id=file_id,
        url="https://example.org/file",
        size=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        license="MIT",
        target=f"ComfyUI/models/vae/{name}",
        profiles=frozenset(Profile),
        tier=Tier.CORE,
    )


def never() -> bool:
    return False


def put(folder: Path, data: bytes = DATA, name: str = "vae.safetensors") -> Path:
    path = folder / "models" / "vae" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def test_known_roots_reads_comfy_desktop_installations(tmp_path):
    base = tmp_path / "Desktop Models"
    (base / "models").mkdir(parents=True)
    appdata = tmp_path / "AppData"
    (appdata / "ComfyUI").mkdir(parents=True)
    (appdata / "ComfyUI" / "installations.json").write_text(
        json.dumps([{"basePath": str(base)}, {"basePath": str(tmp_path / "gone")}]),
        encoding="utf-8",
    )

    roots = known_roots(tmp_path / "home", appdata)

    assert roots == [base]


def test_known_roots_reads_the_legacy_config_base_path(tmp_path):
    base = tmp_path / "Legacy"
    base.mkdir()
    appdata = tmp_path / "AppData"
    (appdata / "ComfyUI").mkdir(parents=True)
    (appdata / "ComfyUI" / "config.json").write_text(
        json.dumps({"basePath": str(base)}), encoding="utf-8"
    )

    assert known_roots(tmp_path / "home", appdata) == [base]


def test_known_roots_reads_an_installations_list_inside_the_config(tmp_path):
    first, second = tmp_path / "One", tmp_path / "Two"
    first.mkdir()
    second.mkdir()
    appdata = tmp_path / "AppData"
    (appdata / "ComfyUI").mkdir(parents=True)
    (appdata / "ComfyUI" / "config.json").write_text(
        json.dumps({"installations": [{"basePath": str(first)}, str(second)]}), encoding="utf-8"
    )

    assert known_roots(tmp_path / "home", appdata) == [first, second]


@pytest.mark.parametrize("text", ["{not json", "[1, 2]", '{"basePath": 5}', ""])
def test_known_roots_tolerates_garbled_desktop_files(tmp_path, text):
    appdata = tmp_path / "AppData"
    (appdata / "ComfyUI").mkdir(parents=True)
    for name in ("config.json", "installations.json"):
        (appdata / "ComfyUI" / name).write_text(text, encoding="utf-8")

    assert known_roots(tmp_path / "home", appdata) == []


def test_known_roots_finds_documents_and_portable_folders_only_when_they_exist(tmp_path):
    home = tmp_path / "home"
    (home / "Documents" / "ComfyUI" / "models").mkdir(parents=True)
    (home / "Documents" / "ComfyUI-beta" / "models").mkdir(parents=True)
    (home / "Documents" / "ComfyUI-empty").mkdir(parents=True)
    (home / "ComfyUI_windows_portable" / "ComfyUI").mkdir(parents=True)
    drive = tmp_path / "D"
    (drive / "ComfyUI_windows_portable" / "ComfyUI").mkdir(parents=True)

    roots = known_roots(home, None, (drive, tmp_path / "E"))

    assert roots == [
        home / "Documents" / "ComfyUI",
        home / "Documents" / "ComfyUI-beta",
        home / "ComfyUI_windows_portable" / "ComfyUI",
        drive / "ComfyUI_windows_portable" / "ComfyUI",
    ]


def test_known_roots_is_empty_on_a_bare_machine(tmp_path):
    assert known_roots(tmp_path / "home", tmp_path / "AppData") == []


def test_scan_accepts_matching_hash_and_rejects_same_name_different_hash(tmp_path):
    fake = put(tmp_path / "fake", b"x" * len(DATA))
    real = put(tmp_path / "real")
    cache = tmp_path / "cache" / "hashes.json"

    found = scan([tmp_path / "fake", tmp_path / "real"], [wanted()], cache, never)

    assert found == {"vae": real}
    assert fake.exists()


def test_scan_finds_nothing_when_no_name_and_size_match(tmp_path):
    put(tmp_path / "a", name="other.safetensors")
    put(tmp_path / "b", data=DATA + b"!")

    found = scan([tmp_path / "a", tmp_path / "b"], [wanted()], tmp_path / "hashes.json", never)

    assert found == {}


def test_scan_uses_the_cache_and_does_not_rehash(tmp_path, monkeypatch):
    put(tmp_path / "models")
    cache = tmp_path / "hashes.json"
    calls: list[Path] = []
    original = discover.sha256_file

    def counting(path, *arguments):
        calls.append(path)
        return original(path, *arguments)

    monkeypatch.setattr(discover, "sha256_file", counting)

    first = scan([tmp_path / "models"], [wanted()], cache, never)
    second = scan([tmp_path / "models"], [wanted()], cache, never)

    assert first == second != {}
    assert len(calls) == 1


def test_scan_rehashes_a_file_whose_mtime_changed(tmp_path, monkeypatch):
    path = put(tmp_path / "models")
    cache = tmp_path / "hashes.json"
    scan([tmp_path / "models"], [wanted()], cache, never)
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    calls: list[Path] = []
    original = discover.sha256_file
    monkeypatch.setattr(
        discover, "sha256_file", lambda path, *rest: (calls.append(path), original(path, *rest))[1]
    )

    scan([tmp_path / "models"], [wanted()], cache, never)

    assert len(calls) == 1


def test_scan_does_not_hash_files_that_only_share_the_name(tmp_path, monkeypatch):
    put(tmp_path / "models", b"short")
    monkeypatch.setattr(
        discover, "sha256_file", lambda *arguments: pytest.fail("hashed a non-candidate")
    )

    assert scan([tmp_path / "models"], [wanted()], tmp_path / "hashes.json", never) == {}


def test_scan_stops_when_cancelled(tmp_path):
    put(tmp_path / "models")

    with pytest.raises(DownloadCancelled):
        scan([tmp_path / "models"], [wanted()], tmp_path / "hashes.json", lambda: True)


def test_scan_reports_progress_while_hashing(tmp_path):
    put(tmp_path / "models")
    reports: list[float] = []

    scan([tmp_path / "models"], [wanted()], tmp_path / "h.json", never, reports.append)

    assert reports
    assert reports[-1] == 1.0
    assert reports == sorted(reports)


def test_scan_skips_the_folder_it_was_told_to_ignore(tmp_path):
    put(tmp_path / "engine")

    found = scan([tmp_path], [wanted()], tmp_path / "h.json", never, skip=tmp_path / "engine")

    assert found == {}


def test_scan_survives_a_garbled_cache(tmp_path):
    real = put(tmp_path / "models")
    cache = tmp_path / "hashes.json"
    cache.write_text("{not json", encoding="utf-8")

    assert scan([tmp_path / "models"], [wanted()], cache, never) == {"vae": real}


def test_still_valid_drops_deleted_and_modified_files(tmp_path):
    kept = put(tmp_path / "kept", name="kept.safetensors")
    gone = put(tmp_path / "gone", name="gone.safetensors")
    changed = put(tmp_path / "changed", name="changed.safetensors")
    cache = tmp_path / "hashes.json"
    files = [
        wanted("kept", "kept.safetensors"),
        wanted("gone", "gone.safetensors"),
        wanted("changed", "changed.safetensors"),
    ]
    roots = [tmp_path / "kept", tmp_path / "gone", tmp_path / "changed"]
    reused = scan(roots, files, cache, never)
    gone.unlink()
    changed.write_bytes(DATA + b"edited")

    result = still_valid(reused, cache)

    assert result == {"kept": kept}


def test_still_valid_drops_files_missing_from_the_cache(tmp_path):
    path = put(tmp_path / "models")

    assert still_valid({"vae": path}, tmp_path / "missing.json") == {}


def test_machine_roots_put_the_users_folders_first_and_drop_duplicates(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / "Documents" / "ComfyUI" / "models").mkdir(parents=True)
    mine = tmp_path / "mine"
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.delenv("APPDATA", raising=False)

    roots = discover.machine_roots([mine, home / "Documents" / "ComfyUI"])

    assert roots == [mine, home / "Documents" / "ComfyUI"]


def test_scan_skips_a_candidate_it_cannot_read(tmp_path, monkeypatch):
    locked = put(tmp_path / "locked")
    real = put(tmp_path / "real")
    original = discover.sha256_file

    def guarded(path, cancelled, on_bytes):
        if path == locked:
            raise PermissionError("in use")
        return original(path, cancelled, on_bytes)

    monkeypatch.setattr(discover, "sha256_file", guarded)

    found = scan([tmp_path / "locked", tmp_path / "real"], [wanted()], tmp_path / "h.json", never)

    assert found == {"vae": real}


def test_scan_saves_its_cache_even_when_the_file_is_briefly_locked(tmp_path, monkeypatch):
    put(tmp_path / "models" / "vae")
    cache = tmp_path / "cache.json"
    real_replace = Path.replace
    failures = [PermissionError("locked")]

    def replace(self, target):
        if failures:
            raise failures.pop()
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", replace)

    scan([tmp_path], [wanted()], cache, never)

    assert json.loads(cache.read_text(encoding="utf-8"))


def test_machine_roots_probe_only_the_drives_the_machine_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(discover, "os", SimpleNamespace(name="nt", environ={}))
    asked: list[tuple[Path, ...]] = []

    def known(home, appdata, drives=()):
        asked.append(drives)
        return []

    monkeypatch.setattr(discover, "known_roots", known)
    monkeypatch.setattr(discover.machine, "list_drives", lambda: [Path("C:/"), Path("D:/")])

    discover.machine_roots([])

    assert asked == [(Path("C:/"), Path("D:/"))]


def test_likely_present_matches_name_and_size_without_hashing(tmp_path, monkeypatch):
    put(tmp_path / "a")
    put(tmp_path / "b", data=DATA + b"!", name="other.safetensors")
    monkeypatch.setattr(discover, "sha256_file", lambda *args: pytest.fail("hashed"))

    present = discover.likely_present([tmp_path / "a", tmp_path / "b"], [wanted()])

    assert present == {"vae"}
