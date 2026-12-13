import hashlib
from pathlib import Path

import pytest

from wf_create.runtime import files


@pytest.fixture
def no_wait(monkeypatch):
    waits: list[float] = []
    monkeypatch.setattr(files.time, "sleep", waits.append)
    return waits


def locked_for(monkeypatch, times: int) -> list[int]:
    real_replace = Path.replace
    calls: list[int] = []

    def replace(self, target):
        calls.append(1)
        if len(calls) <= times:
            raise PermissionError("another handle has the file open")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", replace)
    return calls


def test_replace_file_moves_the_file_over_the_target(tmp_path):
    source, target = tmp_path / "a.new", tmp_path / "a"
    source.write_bytes(b"new")
    target.write_bytes(b"old")

    files.replace_file(source, target)

    assert target.read_bytes() == b"new"
    assert not source.exists()


def test_replace_file_retries_while_another_handle_holds_the_target(tmp_path, monkeypatch, no_wait):
    source, target = tmp_path / "a.new", tmp_path / "a"
    source.write_bytes(b"new")
    calls = locked_for(monkeypatch, 3)

    files.replace_file(source, target)

    assert target.read_bytes() == b"new"
    assert len(calls) == 4
    assert len(no_wait) == 3


def test_replace_file_gives_up_after_ten_tries(tmp_path, monkeypatch, no_wait):
    source, target = tmp_path / "a.new", tmp_path / "a"
    source.write_bytes(b"new")
    calls = locked_for(monkeypatch, 99)

    with pytest.raises(PermissionError):
        files.replace_file(source, target)

    assert len(calls) == 10


def test_write_text_atomic_replaces_the_file_and_leaves_no_temporary(tmp_path):
    target = tmp_path / "state.json"
    target.write_text("old", encoding="utf-8")

    files.write_text_atomic(target, "new")

    assert target.read_text(encoding="utf-8") == "new"
    assert not files.temporary_path(target).exists()


def test_sha256_file_reports_the_bytes_read_and_matches_hashlib(tmp_path):
    path = tmp_path / "data.bin"
    path.write_bytes(b"abc" * 100)
    seen: list[int] = []

    digest = files.sha256_file(path, lambda: False, seen.append)

    assert digest == hashlib.sha256(b"abc" * 100).hexdigest()
    assert seen == [300]


def test_sha256_file_stops_when_cancelled(tmp_path):
    path = tmp_path / "data.bin"
    path.write_bytes(b"abc")

    with pytest.raises(files.DownloadCancelled):
        files.sha256_file(path, lambda: True)


def test_inside_real_root_follows_links_out_of_the_root(tmp_path):
    root = tmp_path / "root"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (root / "link").symlink_to(outside, target_is_directory=True)

    assert files.inside_real_root(root / "a.bin", root)
    assert not files.inside_real_root(root / "link" / "a.bin", root)
