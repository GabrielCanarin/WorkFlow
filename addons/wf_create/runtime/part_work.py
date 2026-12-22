# The engine work the Parts card's tasks ask for, and the scheduler that runs it. Each task is a
# generator that yields the work it needs next, and the waiting work of all tasks runs as one batch
# of drawings or one batch of questions, so the editor and the vision model each load once per step
# instead of once per part. The engine sits behind Tools, so the tasks are tested without one.
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ..core.cutout import Spot
from ..core.masks import Mask
from ..core.parts_graph import PART_SIZE, Question
from ..core.zoom import Region

# The head every living subject's head and hair start from, a task of its own.
HEAD_TASK = "head with hair"


class Tools(Protocol):
    def reference(self) -> Path: ...

    # One result per request, in order: each drawing's images, each picture's answers.
    def edit(self, edits: Sequence["Edit"]) -> list[list[Path]]: ...

    def ask(self, asks: Sequence["Ask"]) -> list[list[str]]: ...

    # Each named part as SAM marks it in the reference, or None, and the picture that is white
    # over every part it marked.
    def locate(self, names: Sequence[str]) -> tuple[list["Found | None"], Path]: ...

    # One cut-out per request, or None when nothing of the part was left to cut.
    def cut(self, cuts: Sequence["Cut"]) -> list["Cutout | None"]: ...

    # How much of the part in a drawing its narrow cuts would fill, less those in its own pixels.
    def slits(self, image: Path, own: "Own | None") -> float: ...


@dataclass(frozen=True)
class Own:
    # The part as the picture has it, on white, and a picture that is white where the finished
    # drawing shows it, which is also small enough to compare here.
    picture: Path
    mask: Path
    kept: Mask


@dataclass(frozen=True)
class Edit:
    image: Path
    prompt: str
    count: int
    seed: int
    label: str
    second: Path | None = None
    size: int = PART_SIZE
    region: Region | None = None
    # A picture that is black where image 1 stays exactly as it is and white where it is drawn.
    lock: Path | None = None
    # Below 1, image 1 is drawn again from itself instead of from nothing.
    denoise: float = 1.0
    # The part's own pixels, put back over the drawing.
    own: Own | None = None


@dataclass(frozen=True)
class Found:
    spot: Spot
    # The masks of the part's best copy and of all of its copies, over the reference, and the
    # same two small enough to compare here.
    one: Path
    every: Path
    small_one: Mask
    small_every: Mask


@dataclass(frozen=True)
class Cut:
    name: str
    region: Region
    own: Path
    # The masks of the parts in front of this one, taken off it.
    others: tuple[Path, ...]
    # The editor may draw anywhere around the part instead of only close to it.
    free: bool = False
    # The part is in pieces: own holds every one of them, and so must its outline on the close-up.
    every: bool = False


@dataclass(frozen=True)
class Cutout:
    image: Path
    # Two pictures that keep the part's own pixels: one lets the editor draw only close to them,
    # the other anywhere around them.
    lock: Path
    loose: Path
    # Most of the part is behind something else, so the editor has to be told its shape.
    hidden: bool = False
    # None for a hidden part: drawn anywhere, it may not meet the little of it that shows.
    own: Own | None = None


@dataclass(frozen=True)
class Ask:
    image: Path
    questions: tuple[Question, ...]
    framed: bool


@dataclass(frozen=True)
class Wait:
    # Another task's result, such as the head that both the bald head and the hair start from.
    task: str


Request = list[Edit] | list[Ask] | Wait
Task = Generator[Request, object, list[Path]]


def yes(answer: str) -> bool:
    return answer.strip().upper().startswith("YES")


def part_key(name: str, index: int) -> str:
    # Two rows may share a name; the index keeps their tasks apart.
    return f"{name}#{index}"


# The number of batches run so far and what the next one does.
Progress = Callable[[int, str], None]


def run_tasks(tools: Tools, tasks: dict[str, Task], progress: Progress) -> dict[str, list[Path]]:
    # Steps every task to its next request, then runs all waiting requests of one kind together.
    # It keeps to the same kind (and so the same loaded model) while any task still wants it.
    done: dict[str, list[Path]] = {}
    waiting: dict[str, Request] = {}
    for name, task in tasks.items():
        _advance(name, task, None, waiting, done)
    kind: type = Ask
    batches = 0
    while waiting:
        _resolve_waits(tasks, waiting, done)
        ready = {name: request for name, request in waiting.items() if isinstance(request, list)}
        if not ready:
            raise RuntimeError("The parts are waiting on each other.")
        if not any(isinstance(request[0], kind) for request in ready.values()):
            kind = Edit if kind is Ask else Ask
        batch = {name: request for name, request in ready.items() if isinstance(request[0], kind)}
        flat = [item for request in batch.values() for item in request]
        verb = "Drawing" if kind is Edit else "Checking"
        batches += 1
        progress(batches, f"{verb} the {_names(batch)}")
        results = tools.edit(flat) if kind is Edit else tools.ask(flat)
        start = 0
        for name, request in batch.items():
            answer = results[start : start + len(request)]
            start += len(request)
            _advance(name, tasks[name], answer, waiting, done)
    return done


def _resolve_waits(
    tasks: dict[str, Task], waiting: dict[str, Request], done: dict[str, list[Path]]
) -> None:
    for name, request in list(waiting.items()):
        if isinstance(request, Wait) and request.task in done:
            _advance(name, tasks[name], done[request.task], waiting, done)


def _advance(
    name: str,
    task: Task,
    answer: object,
    waiting: dict[str, Request],
    done: dict[str, list[Path]],
) -> None:
    try:
        waiting[name] = task.send(answer)
    except StopIteration as stop:
        waiting.pop(name, None)
        done[name] = stop.value


def _names(batch: dict[str, Request]) -> str:
    names = [name.rpartition("#")[0] for name in batch if name != HEAD_TASK] or ["head"]
    return ", ".join(dict.fromkeys(names))
