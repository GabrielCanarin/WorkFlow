# Notices a finished engine job from a persistent timer, so no modal operator has to wait for it.
from collections.abc import Callable

import bpy

from . import detection, state
from .runtime.jobs import JobState

_POLL_SECONDS = 0.5

# The step to run on the main thread once the job ends, whatever its outcome (ADR 0007).
_follow_up: Callable[[JobState], object] | None = None


def watch(follow_up: Callable[[JobState], object] | None = None) -> None:
    global _follow_up  # noqa: PLW0603 - the pending follow-up of ADR 0007
    _follow_up = follow_up
    if not bpy.app.timers.is_registered(poll):
        bpy.app.timers.register(poll, first_interval=_POLL_SECONDS, persistent=True)


def quads_are_coming() -> bool:
    # Until they are in place, which deletes the last ones.
    return state.retopology_job() is not None and _follow_up is not None


def poll() -> float | None:
    # The worker never touches bpy or the live objects: the queue is built here, on the main thread.
    global _follow_up
    if state.job is None:
        return None
    snapshot = state.job.snapshot()
    if snapshot.running:
        return _POLL_SECONDS

    follow_up, _follow_up = _follow_up, None
    detection.refresh_engine(bpy.context)
    if follow_up is not None:
        follow_up(snapshot)
    # The follow-up may have started another job.
    return None if _follow_up is None else _POLL_SECONDS


def unregister() -> None:
    global _follow_up  # noqa: PLW0603 - the pending follow-up of ADR 0007
    _follow_up = None
    if bpy.app.timers.is_registered(poll):
        bpy.app.timers.unregister(poll)
