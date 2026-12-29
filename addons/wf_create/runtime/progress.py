# How far a retopology is. Its programs run for a long time in silence, so the bar creeps towards
# the next step.
import math
import time
from collections.abc import Mapping

from .files import Cancelled
from .jobs import Report

# How fast the bar moves inside a step whose program does not say how far it is.
_STEP_SECONDS = 25.0


class Progress:
    def __init__(
        self, report: Report, cancelled: Cancelled, steps: Mapping[str, tuple[float, float]]
    ) -> None:
        # The part of the bar each step takes.
        self._steps = steps
        self._report = report
        self._cancelled = cancelled
        self._message = ""
        self._start = self._end = 0.0
        self._since = 0.0
        self._reached = 0.0

    def enter(self, message: str) -> None:
        self._message = message
        self._start, self._end = self._steps[message]
        self._since = time.monotonic()
        self._show(self._start)

    def cancelled(self) -> bool:
        share = 1 - math.exp((self._since - time.monotonic()) / _STEP_SECONDS)
        self._show(self._start + share * (self._end - self._start))
        return self._cancelled()

    def stopped(self) -> bool:
        # For what runs beside the step shown on the bar.
        return self._cancelled()

    def _show(self, place: float) -> None:
        # A step that is done again does not take the bar back.
        self._reached = max(self._reached, place)
        self._report(self._reached, self._message)
