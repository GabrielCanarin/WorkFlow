import hashlib
import os
import urllib.request
import zipfile
from pathlib import Path

import pytest
from builders import remote_file

from wf_create.core.manifest import RemoteFile
from wf_create.runtime import fetch
from wf_create.runtime.fetch import (
    DownloadCancelled,
    DownloadError,
    download,
    extract,
    extract_file,
)

PAYLOAD = bytes(range(256)) * 12288


def make_file(
    data: bytes, url: str, target: str = "models/m.bin", hashed: bool = True
) -> RemoteFile:
    return remote_file("m", data, url=url, target=target, pinned=hashed)


def never() -> bool:
    return False


def ignore(done: int, total: int) -> None:
    return None


def test_download_writes_a_verified_file_and_creates_parent_folders(file_server, tmp_path):
    url = file_server.add("/m.bin", PAYLOAD)
    file = make_file(PAYLOAD, url, target="deep/er/m.bin")

    path = download(file, tmp_path, ignore, never)

    assert path == tmp_path / "deep" / "er" / "m.bin"
    assert path.read_bytes() == PAYLOAD
    assert not path.with_name("m.bin.part").exists()


def test_download_reports_progress_up_to_the_total(file_server, tmp_path):
    url = file_server.add("/m.bin", PAYLOAD)
    seen: list[tuple[int, int]] = []

    download(
        make_file(PAYLOAD, url), tmp_path, lambda done, total: seen.append((done, total)), never
    )

    assert seen[-1] == (len(PAYLOAD), len(PAYLOAD))


def test_download_resumes_from_a_partial_file(file_server, tmp_path):
    url = file_server.add("/m.bin", PAYLOAD)
    file = make_file(PAYLOAD, url)
    part = tmp_path / "models" / "m.bin.part"
    part.parent.mkdir(parents=True)
    part.write_bytes(PAYLOAD[:1000])

    path = download(file, tmp_path, ignore, never)

    assert file_server.requests[-1]["Range"] == "bytes=1000-"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == file.sha256


def test_download_restarts_when_server_ignores_range(file_server, tmp_path):
    url = file_server.add("/m.bin", PAYLOAD, honor_range=False)
    file = make_file(PAYLOAD, url)
    part = tmp_path / "models" / "m.bin.part"
    part.parent.mkdir(parents=True)
    part.write_bytes(PAYLOAD[:1000])

    path = download(file, tmp_path, ignore, never)

    assert file_server.requests[-1]["Range"] == "bytes=1000-"
    assert path.read_bytes() == PAYLOAD


@pytest.mark.parametrize(
    ("prefix", "honor_range"),
    [(0, True), (1000, True), (1000, False)],
    ids=["fresh", "resume", "restart"],
)
def test_download_hashes_while_it_writes_and_never_rereads_the_finished_file(
    file_server, tmp_path, monkeypatch, prefix, honor_range
):
    url = file_server.add("/m.bin", PAYLOAD, honor_range=honor_range)
    file = make_file(PAYLOAD, url)
    part = tmp_path / "models" / "m.bin.part"
    part.parent.mkdir(parents=True)
    if prefix:
        part.write_bytes(PAYLOAD[:prefix])
    monkeypatch.setattr(fetch, "sha256_file", lambda *arguments: pytest.fail("hashed twice"))

    path = download(file, tmp_path, ignore, never)

    assert path.read_bytes() == PAYLOAD


def test_download_discards_a_partial_file_larger_than_expected(file_server, tmp_path):
    url = file_server.add("/m.bin", PAYLOAD)
    part = tmp_path / "models" / "m.bin.part"
    part.parent.mkdir(parents=True)
    part.write_bytes(PAYLOAD + b"extra")

    path = download(make_file(PAYLOAD, url), tmp_path, ignore, never)

    assert file_server.requests[-1]["Range"] is None
    assert path.read_bytes() == PAYLOAD


def test_download_rejects_wrong_hash_and_removes_the_part_file(file_server, tmp_path):
    url = file_server.add("/m.bin", PAYLOAD)
    file = make_file(b"x" * len(PAYLOAD), url)

    with pytest.raises(DownloadError, match="SHA-256"):
        download(file, tmp_path, ignore, never)

    assert not (tmp_path / "models" / "m.bin.part").exists()
    assert not (tmp_path / "models" / "m.bin").exists()


def test_download_rejects_a_resumed_file_with_a_wrong_hash(file_server, tmp_path):
    url = file_server.add("/m.bin", PAYLOAD)
    file = make_file(PAYLOAD, url)
    part = tmp_path / "models" / "m.bin.part"
    part.parent.mkdir(parents=True)
    part.write_bytes(b"\x01" * 1000)

    with pytest.raises(DownloadError, match="SHA-256"):
        download(file, tmp_path, ignore, never)

    assert not part.exists()


def test_download_skips_a_complete_verified_file(file_server, tmp_path):
    url = file_server.add("/m.bin", PAYLOAD)
    file = make_file(PAYLOAD, url)
    target = tmp_path / "models" / "m.bin"
    target.parent.mkdir(parents=True)
    target.write_bytes(PAYLOAD)

    download(file, tmp_path, ignore, never)

    assert file_server.requests == []


def test_download_replaces_a_complete_file_with_a_wrong_hash(file_server, tmp_path):
    url = file_server.add("/m.bin", PAYLOAD)
    file = make_file(PAYLOAD, url)
    target = tmp_path / "models" / "m.bin"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"\x02" * len(PAYLOAD))

    download(file, tmp_path, ignore, never)

    assert target.read_bytes() == PAYLOAD


def test_download_stops_when_cancelled(file_server, tmp_path):
    url = file_server.add("/m.bin", PAYLOAD)
    calls = {"count": 0}

    def cancelled() -> bool:
        calls["count"] += 1
        return calls["count"] > 1

    with pytest.raises(DownloadCancelled):
        download(make_file(PAYLOAD, url), tmp_path, ignore, cancelled)

    part = tmp_path / "models" / "m.bin.part"
    assert part.exists()
    assert 0 < part.stat().st_size < len(PAYLOAD)
    assert not (tmp_path / "models" / "m.bin").exists()


def test_download_unpinned_archive_skips_verification_of_size_and_hash(file_server, tmp_path):
    url = file_server.add("/src.zip", PAYLOAD)
    file = make_file(PAYLOAD, url, target="src.zip", hashed=False)

    path = download(file, tmp_path, ignore, never)

    assert path.read_bytes() == PAYLOAD


def test_download_unpinned_archive_keeps_a_file_from_the_same_url(file_server, tmp_path):
    url = file_server.add("/src.zip", PAYLOAD)
    file = make_file(PAYLOAD, url, target="src.zip", hashed=False)
    download(file, tmp_path, ignore, never)
    (tmp_path / "src.zip").write_bytes(b"kept")
    file_server.requests.clear()

    download(file, tmp_path, ignore, never)

    assert (tmp_path / "src.zip").read_bytes() == b"kept"
    assert file_server.requests == []


@pytest.mark.parametrize("source", [None, "https://example.invalid/old.zip"])
def test_download_unpinned_archive_refetches_a_file_from_another_url(file_server, tmp_path, source):
    # A moved commit pin keeps the archive's name, so the name alone cannot tell the copies apart.
    url = file_server.add("/src.zip", PAYLOAD)
    file = make_file(PAYLOAD, url, target="src.zip", hashed=False)
    (tmp_path / "src.zip").write_bytes(b"old")
    if source is not None:
        (tmp_path / "src.zip.url").write_text(source, encoding="utf-8")

    download(file, tmp_path, ignore, never)

    assert (tmp_path / "src.zip").read_bytes() == PAYLOAD


def test_download_unpinned_archive_restarts_a_partial_file(file_server, tmp_path):
    url = file_server.add("/src.zip", PAYLOAD)
    file = make_file(PAYLOAD, url, target="src.zip", hashed=False)
    (tmp_path / "src.zip.part").write_bytes(b"half")

    path = download(file, tmp_path, ignore, never)

    assert file_server.requests[-1]["Range"] is None
    assert path.read_bytes() == PAYLOAD


def test_download_failed_request_raises_download_error(file_server, tmp_path):
    url = file_server.base + "/missing.bin"

    with pytest.raises(DownloadError, match="404"):
        download(make_file(PAYLOAD, url), tmp_path, ignore, never)


def make_zip(path: Path, entries: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in entries.items():
            archive.writestr(name, data)


def test_download_rejects_a_body_shorter_than_its_content_length(file_server, tmp_path):
    url = file_server.add("/src.zip", PAYLOAD, missing=500)
    file = make_file(PAYLOAD, url, target="src.zip", hashed=False)

    with pytest.raises(DownloadError, match="ended early"):
        download(file, tmp_path, ignore, never)

    assert not (tmp_path / "src.zip").exists()
    assert (tmp_path / "src.zip.part").exists()


def test_extract_reports_a_corrupt_archive_as_download_error(tmp_path):
    archive = tmp_path / "a.zip"
    archive.write_bytes(b"not a zip")

    with pytest.raises(DownloadError):
        extract(archive, tmp_path / "out")


def test_extract_rejects_path_traversal_and_writes_nothing(tmp_path):
    archive = tmp_path / "a.zip"
    make_zip(archive, {"top/ok.txt": b"ok", "top/../../evil.txt": b"bad"})
    destination = tmp_path / "out"

    with pytest.raises(DownloadError, match="evil"):
        extract(archive, destination)

    assert not destination.exists() or not any(destination.rglob("*"))
    assert not (tmp_path / "evil.txt").exists()


def test_extract_unpacks_a_zip_without_its_top_folder(tmp_path):
    make_zip(tmp_path / "a.zip", {"top/a.txt": b"A", "top/sub/b.txt": b"B"})

    extract(tmp_path / "a.zip", tmp_path / "out")

    assert (tmp_path / "out" / "a.txt").read_bytes() == b"A"
    assert (tmp_path / "out" / "sub" / "b.txt").read_bytes() == b"B"


def test_extract_file_pulls_one_member_by_full_name(tmp_path):
    archive = tmp_path / "uv.whl"
    make_zip(archive, {"uv-1.data/scripts/uv": b"BIN", "uv-1/other": b"no"})

    path = extract_file(archive, "uv-1.data/scripts/uv", tmp_path / "bin" / "uv")

    assert path == tmp_path / "bin" / "uv"
    assert path.read_bytes() == b"BIN"
    assert not (tmp_path / "bin" / "other").exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX executable bit")
def test_extract_file_sets_the_executable_bit_on_posix(tmp_path):
    archive = tmp_path / "uv.whl"
    make_zip(archive, {"uv": b"BIN"})

    path = extract_file(archive, "uv", tmp_path / "uv_out")

    assert os.access(path, os.X_OK)


def test_extract_file_missing_member_raises(tmp_path):
    archive = tmp_path / "uv.whl"
    make_zip(archive, {"a": b"1"})

    with pytest.raises(DownloadError, match="scripts/uv"):
        extract_file(archive, "scripts/uv", tmp_path / "uv_out")


def test_download_keeps_a_changed_final_file_until_the_new_one_is_verified(file_server, tmp_path):
    url = file_server.base + "/missing.bin"
    target = tmp_path / "models" / "m.bin"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"x" * len(PAYLOAD))

    with pytest.raises(DownloadError):
        download(make_file(PAYLOAD, url), tmp_path, ignore, never)

    assert target.read_bytes() == b"x" * len(PAYLOAD)


def test_download_stops_hashing_a_complete_file_when_cancelled(tmp_path):
    target = tmp_path / "models" / "m.bin"
    target.parent.mkdir()
    target.write_bytes(PAYLOAD)
    file = make_file(PAYLOAD, "http://127.0.0.1:9/unused", target="models/m.bin")
    asked: list[int] = []

    def cancelled() -> bool:
        asked.append(1)
        return len(asked) > 1

    with pytest.raises(DownloadCancelled):
        download(file, tmp_path, ignore, cancelled)

    assert target.read_bytes() == PAYLOAD


def test_download_stops_hashing_a_finished_part_file_when_cancelled(tmp_path):
    part = tmp_path / "models" / "m.bin.part"
    part.parent.mkdir()
    part.write_bytes(PAYLOAD)
    file = make_file(PAYLOAD, "http://127.0.0.1:9/unused", target="models/m.bin")
    asked: list[int] = []

    def cancelled() -> bool:
        asked.append(1)
        return len(asked) > 1

    with pytest.raises(DownloadCancelled):
        download(file, tmp_path, ignore, cancelled)

    assert part.is_file()
    assert not (tmp_path / "models" / "m.bin").exists()


def test_download_uses_the_timeout_it_is_given(file_server, tmp_path, monkeypatch):
    url = file_server.add("/m.bin", PAYLOAD)
    seen: list[float] = []
    real_urlopen = urllib.request.urlopen

    def spy(request, timeout=None):
        seen.append(timeout)
        return real_urlopen(request, timeout=timeout)

    monkeypatch.setattr(urllib.request, "urlopen", spy)

    download(make_file(PAYLOAD, url), tmp_path, ignore, never, timeout=7)

    assert seen == [7]


def test_extract_file_writes_beside_the_destination_and_swaps_it_in(tmp_path, monkeypatch):
    archive = tmp_path / "uv.whl"
    make_zip(archive, {"uv": b"NEW"})
    destination = tmp_path / "bin" / "uv"
    destination.parent.mkdir()
    destination.write_bytes(b"OLD")
    seen: list[bytes] = []
    real_replace = Path.replace

    def replace(self, target):
        seen.append(destination.read_bytes())
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", replace)

    extract_file(archive, "uv", destination)

    assert seen == [b"OLD"]
    assert destination.read_bytes() == b"NEW"
    assert [path.name for path in destination.parent.iterdir()] == ["uv"]


def test_extract_file_survives_a_target_that_is_briefly_locked(tmp_path, monkeypatch):
    archive = tmp_path / "uv.whl"
    make_zip(archive, {"uv": b"NEW"})
    real_replace = Path.replace
    failures = [PermissionError("locked")]

    def replace(self, target):
        if failures:
            raise failures.pop()
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", replace)

    extract_file(archive, "uv", tmp_path / "uv_out")

    assert (tmp_path / "uv_out").read_bytes() == b"NEW"
