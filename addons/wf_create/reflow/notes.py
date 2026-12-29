# What a run did, second by second, and what it left out: read when a mesh comes out badly.
import contextlib
import time
import traceback
from collections.abc import Callable, Iterator

from ..runtime.path_run import Stage


class Notes:
    def __init__(self, told: Callable[[Stage], None]) -> None:
        # `told` hears of every stage that begins.
        self._told = told
        self._since = time.monotonic()
        self._lines: list[str] = []

    @property
    def text(self) -> str:
        return "\n".join(self._lines)

    def begin(self, stage: Stage) -> None:
        self._told(stage)
        self.add(stage)

    def add(self, line: str) -> None:
        self._lines.append(f"{time.monotonic() - self._since:.1f} s: {line}")

    @contextlib.contextmanager
    def without(self, step: str) -> Iterator[None]:
        # The run goes on without a step that breaks.
        try:
            yield
        except Exception as error:
            traceback.print_exc()
            self.add(f"without {step}: {type(error).__name__}: {error}")
