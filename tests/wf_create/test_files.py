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
