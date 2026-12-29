# Runs the programs a retopology needs, in the background and with files in a folder of their own:
# one that does its work and ends, or a second Blender that stays open from one step to the next.
import contextlib
import itertools
import json
import math
import subprocess
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import IO, Self

from .files import Cancelled
from .processes import clean_environment, kill_tree, process_options

_WORKER = Path(__file__).resolve().parents[1] / "geometry_worker.py"
_POLL_SECONDS = 0.005
_HELD_SECONDS = 5.0
_LOG_LINES = 3
_FAREWELLS = ("Error: script failed", "Blender quit")


class ProgramError(RuntimeError):
    pass


class ProgramCancelled(RuntimeError):  # noqa: N818 - a signal, not a failure
    pass


def run_program(
    command: Sequence[Path | str],
    work: Path,
    cancelled: Cancelled,
    settings: dict[str, str] | None = None,
    longest: float = math.inf,
) -> None:
    # File names relative to the work folder: the programs misread paths with accents on Windows.
    # One that takes more than the `longest` seconds is given up. What it could read stays open and
    # empty for as long as this process is there.
    log = work / "log.txt"
    with log.open("wb") as output:
        process = _started(command, work, output, settings, stdin=subprocess.PIPE)
        given_up = time.monotonic() + longest

        def late() -> bool:
            if time.monotonic() > given_up:
                raise ProgramError(f"{Path(command[0]).stem} took too long.")
            return False

        try:
            _wait(process, late, log, cancelled)
        finally:
            _close(process)
            process.stdin.close()


class GeometryWorker:
    # Opening Blender takes longer than most of the steps it does here. It ends with this process,
    # because then nobody holds the other end of what it reads.
    def __init__(self, blender: Sequence[str], work: Path, name: str = "geometry") -> None:
        self._command = [*blender, str(_WORKER)]
        self._work = work
        self._name = name
        self._log = work / f"{name}.txt"
        self._answers = itertools.count()
        # The answers it still owes.
        self._owed: set[Path] = set()

    def __enter__(self) -> Self:
        # The vectors are short: sharing them between threads takes longer than the sums.
        one_thread = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
        with self._log.open("wb") as output:
            self._process = _started(
                self._command, self._work, output, one_thread, stdin=subprocess.PIPE
            )
        self._owed.clear()
        return self

    def __exit__(self, *_: object) -> None:
        with contextlib.suppress(OSError):
            self._process.stdin.close()
        _close(self._process)

    def ready_again(self) -> None:
        # One that was stopped in the middle of a step would go on with it, on the files of the next
        # run. It is opened again.
        if self._owed:
            self.__exit__()
            self.__enter__()

    def run(self, arguments: Sequence[str], cancelled: Cancelled) -> None:
        # The step, the number of quads and the files, by their names in the work folder.
        answer = self._work / f"{self._name}{next(self._answers)}.answer"
        line = json.dumps({"answer": answer.name, "arguments": list(arguments)})
        self._owed.add(answer)
        # One that has ended already is told apart below, by its log.
        with contextlib.suppress(OSError):
            self._process.stdin.write(f"{line}\n".encode("ascii"))
            self._process.stdin.flush()
        _wait(self._process, answer.is_file, self._log, cancelled)
        if not answer.is_file():
            raise ProgramError(f"Blender closed before the end: {_ending(self._log)}")
        self._owed.discard(answer)
        if refusal := _read(answer):
            raise ProgramError(refusal)


def _started(
    command: Sequence[Path | str],
    work: Path,
    output: IO[bytes],
    settings: dict[str, str] | None,
    stdin: int = subprocess.DEVNULL,
) -> subprocess.Popen[bytes]:
    try:
        return subprocess.Popen(
            command,
            cwd=work,
            stdin=stdin,
            stdout=output,
            stderr=subprocess.STDOUT,
            env=clean_environment(_own_temporary_folder(work) | (settings or {})),
            **process_options(),
        )
    except OSError as error:
        raise ProgramError(f"A helper program could not start: {error}.") from error


def _own_temporary_folder(work: Path) -> dict[str, str]:
    # Blender makes a folder there each time it opens, and leaves it when it is stopped.
    return dict.fromkeys(("TMPDIR", "TMP", "TEMP"), str(work.resolve()))


def _wait(
    process: subprocess.Popen[bytes], done: Callable[[], bool], log: Path, cancelled: Cancelled
) -> None:
    # Until it is done or ends by itself.
    while not done() and process.poll() is None:
        if cancelled():
            raise ProgramCancelled("Cancelled.")
        time.sleep(_POLL_SECONDS)
    if process.returncode:
        raise ProgramError(f"A helper program stopped (code {process.returncode}): {_ending(log)}")


def _read(answer: Path) -> str:
    # Windows may hold on to a file for a moment after it got its name.
    given_up = time.monotonic() + _HELD_SECONDS
    while True:
        try:
            return answer.read_text(encoding="utf-8")
        except PermissionError:
            if time.monotonic() > given_up:
                raise
            time.sleep(_POLL_SECONDS)


def _close(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is None:
        kill_tree(process)


def _ending(log: Path) -> str:
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    # What Blender says of itself after a script broke would hide why it did.
    told = [line for line in lines if line.strip() and not line.startswith(_FAREWELLS)]
    return " ".join(told[-_LOG_LINES:])
