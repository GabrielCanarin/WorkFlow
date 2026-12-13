import threading

import bpy
import pytest

import wf_create
from wf_create import state
from wf_create.runtime.background import QueueState

GB = 1024**3


class FakeBackground:
    def __init__(self, running: bool = False) -> None:
        self.running = running
        self.started = 0
        self.stopped = 0

    def snapshot(self) -> QueueState:
        return QueueState(running=self.running, total_bytes=GB)

    def start(self) -> bool:
        self.started += 1
        self.running = True
        return True

    def stop(self) -> None:
        self.stopped += 1
        self.running = False


@pytest.fixture
def registered(tmp_path, monkeypatch):
    monkeypatch.setattr(state, "engine_root", lambda: tmp_path / "engine")
    wf_create.register()
    yield
    wf_create.unregister()


def test_stop_downloads_stops_the_background_queue(registered, monkeypatch):
    fake = FakeBackground(running=True)
    monkeypatch.setattr(state, "background", fake)

    result = bpy.ops.wf_create.stop_downloads()

    assert result == {"FINISHED"}
    assert fake.stopped == 1


def test_stop_downloads_is_unavailable_when_nothing_runs(registered, monkeypatch):
    monkeypatch.setattr(state, "background", FakeBackground())

    assert not bpy.ops.wf_create.stop_downloads.poll()


def test_resume_downloads_continues_the_stopped_queue(registered, monkeypatch):
    fake = FakeBackground()
    monkeypatch.setattr(state, "background", fake)
    monkeypatch.setattr(state, "online", lambda: True)

    result = bpy.ops.wf_create.resume_downloads()

    assert result == {"FINISHED"}
    assert fake.started == 1


def test_resume_downloads_cancels_without_online_access_and_starts_nothing(registered, monkeypatch):
    fake = FakeBackground()
    monkeypatch.setattr(state, "background", fake)
    monkeypatch.setattr(state, "online", lambda: False)

    with pytest.raises(RuntimeError, match="Allow Online Access"):
        bpy.ops.wf_create.resume_downloads()

    assert fake.started == 0


def test_resume_downloads_is_unavailable_while_the_queue_runs(registered, monkeypatch):
    monkeypatch.setattr(state, "background", FakeBackground(running=True))

    assert not bpy.ops.wf_create.resume_downloads.poll()


def test_resume_downloads_is_unavailable_while_a_job_runs(registered, monkeypatch):
    monkeypatch.setattr(state, "background", FakeBackground())
    gate = threading.Event()
    state.job.start(lambda report, cancelled: gate.wait(5.0))

    available = bpy.ops.wf_create.resume_downloads.poll()
    gate.set()
    state.job.join(5)

    assert not available
