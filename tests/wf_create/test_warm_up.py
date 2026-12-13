import threading

import bpy
from engine_doubles import FakeSession, install_fake_engine

from wf_create import state
from wf_create.core.profiles import Profile


def wait_until(condition) -> bool:
    event = threading.Event()
    for _ in range(100):
        if condition():
            return True
        event.wait(0.02)
    return condition()


def test_warm_up_starts_an_installed_engine_in_the_background(registered, monkeypatch):
    install_fake_engine(registered)
    session = FakeSession()
    monkeypatch.setattr(state, "session", session)

    assert state.warm_up_engine(Profile.LIGHT) is True
    assert wait_until(lambda: session.started)
    assert not state.job_running()


def test_warm_up_does_nothing_when_the_engine_is_not_installed(registered, monkeypatch):
    session = FakeSession()
    monkeypatch.setattr(state, "session", session)

    assert state.warm_up_engine(Profile.LIGHT) is False
    assert not session.started


def test_warm_up_does_nothing_when_the_engine_already_runs(registered, monkeypatch):
    install_fake_engine(registered)
    session = FakeSession()
    session.started = True
    monkeypatch.setattr(state, "session", session)

    assert state.warm_up_engine(Profile.LIGHT) is False


def test_open_canvas_warms_up_the_engine(registered, monkeypatch):
    calls = []
    monkeypatch.setattr(state, "warm_up_engine", lambda profile: calls.append(profile) or True)

    bpy.ops.wf_create.open_canvas()

    assert calls == [Profile(bpy.context.window_manager.wf_create.profile)]
