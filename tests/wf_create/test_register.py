import bpy

import wf_create
from wf_create import state


def test_register_and_unregister_leave_no_property_behind():
    wf_create.register()
    assert hasattr(bpy.types.WindowManager, "wf_create")
    assert hasattr(bpy.types.Object, "wf_create_retopology")
    assert not hasattr(bpy.types.Scene, "wf_create")
    wf_create.unregister()
    assert not hasattr(bpy.types.WindowManager, "wf_create")
    assert not hasattr(bpy.types.Object, "wf_create_retopology")


def test_unregister_stops_the_engine_and_removes_the_exit_hook(monkeypatch):
    events: list[tuple[str, object]] = []

    class FakeSession:
        def __init__(self, *arguments: object) -> None:
            return None

        def stop(self) -> None:
            events.append(("stop", None))

        def running(self) -> bool:
            return False

    monkeypatch.setattr(state, "EngineSession", FakeSession)
    monkeypatch.setattr(state.atexit, "register", lambda hook: events.append(("register", hook)))
    monkeypatch.setattr(
        state.atexit, "unregister", lambda hook: events.append(("unregister", hook))
    )

    wf_create.register()
    session = state.session
    job, heat_job, crease_job = state.job, state.heat_job, state.crease_job
    wf_create.unregister()

    assert events[0] == ("register", session.stop)
    assert ("register", job.abort) in events
    assert ("stop", None) in events
    assert ("unregister", job.abort) in events
    assert ("unregister", heat_job.abort) in events
    assert ("unregister", crease_job.abort) in events
    assert events[-1] == ("unregister", session.stop)
    assert state.session is None
    assert state.job is None
    assert state.heat_job is None
    assert state.crease_job is None
