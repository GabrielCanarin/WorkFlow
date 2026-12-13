import os
import threading
from pathlib import Path

import pytest

from wf_create.core.engine_cli import EnginePaths
from wf_create.core.install_plan import InstallState, dump_state, finish_step, record_download
from wf_create.runtime import install_state
from wf_create.runtime.install_state import read_state, update_state


@pytest.fixture
def paths(tmp_path) -> EnginePaths:
    root = tmp_path / "engine"
    root.mkdir()
    return EnginePaths(root)


def test_read_state_without_a_file_is_empty(paths):
    assert read_state(paths) == InstallState()


def test_update_state_writes_the_changed_state_and_returns_it(paths):
    result = update_state(paths, lambda current: finish_step(current, "uv"))

    assert result.done == frozenset({"uv"})
    assert read_state(paths) == result
    assert not paths.state_file.with_name(paths.state_file.name + ".tmp").exists()


def test_update_state_builds_on_what_is_already_stored(paths):
    update_state(paths, lambda current: finish_step(current, "uv"))

    update_state(paths, lambda current: record_download(current, "downloads/a", "f" * 64))

    stored = read_state(paths)
    assert stored.done == frozenset({"uv"})
    assert stored.downloaded == {"downloads/a": "f" * 64}


def test_update_state_from_many_threads_loses_no_update(paths):
    names = [f"step{index}" for index in range(40)]
    start = threading.Event()

    def add(name: str) -> None:
        start.wait()
        update_state(paths, lambda current: finish_step(current, name))

    threads = [threading.Thread(target=add, args=(name,)) for name in names]
    for thread in threads:
        thread.start()
    start.set()
    for thread in threads:
        thread.join()

    assert read_state(paths).done == frozenset(names)


def test_update_state_leaves_the_file_untouched_when_the_change_fails(paths):
    update_state(paths, lambda current: finish_step(current, "uv"))

    def broken(current: InstallState) -> InstallState:
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        update_state(paths, broken)

    assert read_state(paths).done == frozenset({"uv"})


def test_read_state_waits_for_a_write_in_progress(paths):
    update_state(paths, lambda current: finish_step(current, "uv"))
    finished = threading.Event()

    def read() -> None:
        read_state(paths)
        finished.set()

    with install_state._WRITE_LOCK:
        thread = threading.Thread(target=read)
        thread.start()
        assert not finished.wait(0.2)

    thread.join(5.0)
    assert finished.is_set()


def test_update_state_survives_a_state_file_another_handle_has_open(paths, monkeypatch):
    update_state(paths, lambda current: finish_step(current, "uv"))
    real_replace = Path.replace
    failures = [PermissionError("locked"), PermissionError("locked")]

    def replace(self, target):
        if failures:
            raise failures.pop()
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", replace)

    update_state(paths, lambda current: finish_step(current, "python"))

    assert read_state(paths).done == frozenset({"uv", "python"})


def test_read_state_parses_the_file_only_when_it_changed(paths, monkeypatch):
    update_state(paths, lambda current: finish_step(current, "uv"))
    parsed: list[int] = []
    real_load = install_state.load_state

    def counting(text: str):
        parsed.append(1)
        return real_load(text)

    monkeypatch.setattr(install_state, "load_state", counting)

    first = read_state(paths)
    second = read_state(paths)

    assert first == second
    assert len(parsed) <= 1

    paths.state_file.write_text(dump_state(InstallState(frozenset({"other"}))), encoding="utf-8")
    os.utime(paths.state_file, ns=(1, 1))

    assert read_state(paths).done == frozenset({"other"})
