import threading
from concurrent.futures import Future, ThreadPoolExecutor

import numpy
import pytest

from wf_create.runtime.corner_run import FOLLOWED, PLAIN
from wf_create.runtime.programs import ProgramError
from wf_create.runtime.retopology_part import Idle, PartRun
from wf_create.runtime.twin_run import Asked, Filling, Twin, TwinRun, saved_twin


class Recorder:
    # Takes the steps down, and finds one part of so many quads that differs.
    def __init__(self, work, room: float) -> None:
        self.steps, self.work, self.room = [], work, room
        self._lock = threading.Lock()

    def run(self, arguments, _cancelled) -> None:
        with self._lock:
            self.steps.append(arguments)
        step, *_, output = arguments
        if step == "count_flaws":
            numpy.save(self.work / output, numpy.array(5.0 if "above" in output else 2.0))
        elif step == "divide":
            found = {"room0": self.room, "lost0": 100.0, "ends0": numpy.array([8])}
            numpy.savez(self.work / output, parts=1, **found)
        elif step == "even":
            for name in arguments[-2:]:
                numpy.savez(self.work / name, share=1.0)
        elif step == "open_part":
            raise ProgramError("Nothing fits.")

    def ready_again(self) -> None:
        pass


class Corners:
    # Lays the plain quads once, and the ones that follow the corners after them.
    def on_side(self, _side, _name) -> None:
        pass

    def share_of(self, _side) -> float:
        return 0.8

    def follow(self, side, _quads) -> Future:
        numpy.savez(side.path(FOLLOWED))
        done = Future()
        done.set_result(None)
        return done

    def held(self, lay, follow, _following, share) -> str:
        lay(share, PLAIN)
        follow()
        return FOLLOWED


def made(
    tmp_path, monkeypatch, room: float, guides: str = "", side: int | None = None
) -> tuple[Twin, Recorder]:
    monkeypatch.setattr(PartRun, "rebuilt", lambda *_: _Nothing())
    for name in ("layout", "traced", "place_calmest"):
        monkeypatch.setattr(PartRun, name, lambda *_: None)
    recorder = Recorder(tmp_path, room)
    run = PartRun(recorder, None, tmp_path, lambda: False, Idle([recorder]))
    asked = Asked(dense=100, side=50, final=0, sizes=(), guides=lambda: guides)

    sides = TwinRun(run, recorder, asked, lambda _: None, Corners())
    twin, rebuilt = sides.made(Twin(0.0, 0.0, numpy.zeros(1, dtype=bool), side), None, None)
    assert isinstance(rebuilt, _Nothing)
    sides.held(twin.side)
    return twin, recorder


class _Nothing:
    vertices = triangles = ()


def test_made_keeps_the_side_with_the_fewest_flaws(tmp_path, monkeypatch):
    twin, recorder = made(tmp_path, monkeypatch, room=100)

    assert twin.side == -1
    assert [step[2] for step in recorder.steps if step[0] == "divide"] == ["-1", "-1"]


def test_made_makes_only_the_side_it_has_to(tmp_path, monkeypatch):
    twin, recorder = made(tmp_path, monkeypatch, room=100, side=1)

    assert twin.side == 1
    assert [step[2] for step in recorder.steps if step[0] == "even"] == ["1"]


@pytest.mark.parametrize(("told", "side"), [({}, None), ({"side": -1}, -1)])
def test_saved_twin_knows_the_side_that_has_to_be_made(tmp_path, told, side):
    apart = numpy.zeros(1, dtype=bool)
    numpy.savez(tmp_path / "twin.npz", alike=True, turn=0.0, place=0.5, apart=apart, **told)

    twin = saved_twin(PartRun(None, None, tmp_path, lambda: False, Idle([])))

    assert (twin.place, twin.side) == (0.5, side)


@pytest.mark.parametrize(("room", "tries"), [(100, 6), (5, 1)])
def test_made_lays_a_part_out_once_for_each_number_of_quads(tmp_path, monkeypatch, room, tries):
    _, recorder = made(tmp_path, monkeypatch, room)

    outputs = [step[-1] for step in recorder.steps if step[0] == "open_part"]
    # The plain quads and the ones that follow the corners.
    assert len(outputs) == 2 * tries
    assert len(set(outputs)) == tries


def test_made_leaves_the_reflected_quads_where_nothing_fits(tmp_path, monkeypatch):
    _, recorder = made(tmp_path, monkeypatch, room=100)

    sewn = [step[-1] for step in recorder.steps if step[0] == "sew"]
    assert sewn == [PLAIN, FOLLOWED]


def test_made_turns_the_guides_with_the_shape(tmp_path, monkeypatch):
    _, recorder = made(tmp_path, monkeypatch, room=5, guides="guides.npz")

    turned = {step[-1] for step in recorder.steps if step[0] == "turn_guides"}
    designed = {step[-2] for step in recorder.steps if step[0] == "design"}
    divided = {step[-2] for step in recorder.steps if step[0] == "divide"}
    assert len(turned) == 2
    assert designed == turned
    assert divided < turned


def test_held_lays_as_many_quads_as_the_thinner_rows_leave_room_for(tmp_path, monkeypatch):
    _, recorder = made(tmp_path, monkeypatch, room=5)

    fits = [step[-1] for step in recorder.steps if step[0] == "fit"]
    assert fits == ["0.8"]


class Meeting:
    # Its step ends once as many others have begun.
    def __init__(self, gate: threading.Barrier) -> None:
        self._gate = gate

    def run(self, _arguments, _cancelled) -> None:
        self._gate.wait(timeout=5)


def test_idle_does_as_many_steps_at_once_as_it_has_workers():
    gate = threading.Barrier(2)
    idle = Idle([Meeting(gate), Meeting(gate)])

    with ThreadPoolExecutor(2) as beside:
        steps = [beside.submit(idle.run, ["fit"], lambda: False) for _ in range(4)]

    assert [step.exception() for step in steps] == [None] * 4


class Closing:
    # Closes in its first step and goes on once it is opened again.
    def __init__(self) -> None:
        self._open, self.done = False, 0

    def run(self, _arguments, _cancelled) -> None:
        if not self._open:
            raise ProgramError("Blender closed before the end.")
        self.done += 1

    def ready_again(self) -> None:
        self._open = True


@pytest.mark.parametrize("way", ["run", "one"])
def test_idle_opens_a_worker_that_closed_before_the_next_step(tmp_path, way):
    worker = Closing()
    idle = Idle([worker])

    def step() -> None:
        if way == "run":
            return idle.run(["fit"], lambda: False)
        with idle.one(PartRun(worker, None, tmp_path, lambda: False, idle)) as run:
            return run.step("fit", 0)

    with pytest.raises(ProgramError, match="closed before the end"):
        step()
    step()

    assert worker.done == 1


def test_made_stops_at_a_part_with_few_flaws_whatever_the_rows_of_the_whole_mesh(
    tmp_path, monkeypatch
):
    tried = []

    def filled(_self, _whole, part: int, quads: int) -> Filling:
        tried.append(quads)
        return Filling(flaws=2, winding=9_000.0, file=f"part{part}_{quads}")

    monkeypatch.setattr("os.cpu_count", lambda: 1)
    monkeypatch.setattr(TwinRun, "_filled", filled)
    _, recorder = made(tmp_path, monkeypatch, room=100)

    sewn = [step[-2:] for step in recorder.steps if step[0] == "sew"]
    assert set(tried) == {100, 120}
    assert len(sewn) == 2


@pytest.mark.parametrize(
    ("flaws", "chosen"),
    # One with a hole and shorter rows, and then two that are both bad.
    [({100: 2, 120: 86}, "part0_100"), ({100: 60, 120: 86}, "part0_100")],
)
def test_made_takes_no_part_with_a_hole_for_its_shorter_rows(tmp_path, monkeypatch, flaws, chosen):
    def filled(_self, _whole, part: int, quads: int) -> Filling:
        winding = 9_000.0 if quads == 100 else 8_000.0
        return Filling(flaws.get(quads, 99), winding, f"part{part}_{quads}")

    monkeypatch.setattr(TwinRun, "_filled", filled)
    _, recorder = made(tmp_path, monkeypatch, room=100)

    sewn = [step[-1] for step in recorder.steps if step[0] == "sew"]
    assert sewn == [chosen, chosen]
