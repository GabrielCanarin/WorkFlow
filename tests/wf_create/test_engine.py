import os
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from wf_create.runtime.engine import EngineError, EngineSession, free_port

FAKE = Path(__file__).with_name("fake_engine.py")


def pid_gone(pid: int, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        try:
            state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        except OSError:
            return True
        if state == "Z":
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def make_session(tmp_path: Path) -> Iterator:
    sessions: list[EngineSession] = []

    def make(delay: float = 0.0, mode: str = "serve", timeout: float = 20.0) -> EngineSession:
        def command(port: int) -> list[str]:
            return [sys.executable, str(FAKE), str(port), str(tmp_path), str(delay), mode]

        session = EngineSession(command, tmp_path, tmp_path / "logs" / "engine.log", timeout)
        sessions.append(session)
        return session

    yield make
    for session in sessions:
        session.stop()


def test_start_waits_until_engine_answers(make_session) -> None:
    session = make_session(delay=1.0)

    port = session.start(lambda: False)

    assert port == session.port
    assert session.alive()


def test_start_twice_reuses_the_running_engine(make_session) -> None:
    session = make_session()

    first = session.start(lambda: False)
    second = session.start(lambda: False)

    assert first == second


def test_free_memory_posts_unload_request(make_session, tmp_path: Path) -> None:
    session = make_session()
    session.start(lambda: False)

    session.free_memory()

    recorded = (tmp_path / "free.log").read_text()
    assert recorded.startswith("/free ")
    assert '"unload_models": true' in recorded
    assert '"free_memory": true' in recorded


def test_stop_kills_engine_and_its_children(make_session, tmp_path: Path) -> None:
    session = make_session()
    session.start(lambda: False)
    child = int((tmp_path / "child.pid").read_text())
    engine = int((tmp_path / "engine.pid").read_text())

    session.stop()

    assert pid_gone(child)
    assert pid_gone(engine)
    assert session.port is None
    assert not session.alive()


def test_stop_twice_is_safe(make_session) -> None:
    session = make_session()
    session.start(lambda: False)

    session.stop()
    session.stop()

    assert session.port is None


def test_stop_before_start_is_safe(make_session) -> None:
    make_session().stop()


def test_start_reports_the_log_path_when_engine_exits_early(make_session, tmp_path: Path) -> None:
    session = make_session(mode="exit")

    with pytest.raises(EngineError, match=r"engine\.log"):
        session.start(lambda: False)

    assert "failing on purpose" in (tmp_path / "logs" / "engine.log").read_text()


def test_start_stops_when_cancelled(make_session, tmp_path: Path) -> None:
    session = make_session(delay=30.0)
    calls = {"count": 0}

    def cancelled() -> bool:
        calls["count"] += 1
        return calls["count"] > 6

    with pytest.raises(EngineError, match="cancelled"):
        session.start(cancelled)

    assert session.port is None
    assert pid_gone(int((tmp_path / "child.pid").read_text()))


def test_start_times_out_and_stops_the_engine(make_session, tmp_path: Path) -> None:
    session = make_session(delay=30.0, timeout=1.0)

    with pytest.raises(EngineError, match="did not answer"):
        session.start(lambda: False)

    assert pid_gone(int((tmp_path / "engine.pid").read_text()))


def test_free_port_returns_a_bindable_port() -> None:
    assert 0 < free_port() < 65536


def test_running_is_true_only_while_the_process_lives(make_session) -> None:
    session = make_session()
    assert not session.running()

    session.start(lambda: False)
    assert session.running()

    session.stop()
    assert not session.running()


def test_stop_during_start_reports_a_cancelled_start(make_session) -> None:
    session = make_session(delay=5.0)
    errors: list[BaseException] = []

    def start() -> None:
        try:
            session.start(lambda: False)
        except EngineError as error:
            errors.append(error)

    worker = threading.Thread(target=start)
    worker.start()
    deadline = time.monotonic() + 5
    while not session.running() and time.monotonic() < deadline:
        time.sleep(0.05)
    session.stop()
    worker.join(10)

    assert not worker.is_alive()
    assert str(errors[0]) == "Engine start cancelled."


def test_session_has_no_extra_models_until_one_is_set(make_session) -> None:
    assert make_session().extra_models is None


def test_relocate_points_the_next_start_at_the_new_folder(make_session, tmp_path: Path) -> None:
    session = make_session()
    moved = tmp_path / "moved"
    moved.mkdir()
    seen: list[int] = []

    def command(port: int) -> list[str]:
        seen.append(port)
        return ["true"]

    session.relocate(command, moved, moved / "engine.log")

    assert session._cwd == moved
    assert session._log == moved / "engine.log"
    assert session._command is command


def test_idle_is_true_when_the_engine_is_not_running(make_session) -> None:
    session = make_session()

    assert session.idle()


def test_idle_is_true_when_the_running_engine_has_an_empty_queue(make_session) -> None:
    session = make_session()
    session.start(lambda: False)

    assert session.idle()


@pytest.mark.parametrize(
    "queue",
    [
        '{"queue_running": [[0, "a"]], "queue_pending": []}',
        '{"queue_running": [], "queue_pending": [[1, "b"]]}',
        "not json",
        '{"queue_running": []}',
    ],
)
def test_idle_is_false_while_a_prompt_runs_waits_or_the_answer_is_unreadable(
    make_session, tmp_path: Path, queue: str
) -> None:
    session = make_session()
    session.start(lambda: False)
    (tmp_path / "queue.json").write_text(queue)

    assert not session.idle()
