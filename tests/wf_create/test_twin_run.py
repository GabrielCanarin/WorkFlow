import threading
from concurrent.futures import Future

import numpy
import pytest

from wf_create.runtime.corner_run import FOLLOWED, PLAIN
from wf_create.runtime.programs import ProgramError
from wf_create.runtime.retopology_part import Idle, PartRun
from wf_create.runtime.twin_run import Asked, Twin, TwinRun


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


class Corners:
    # Lays the plain quads once, and the ones that follow the corners after them.
    def on_side(self, _side, _name) -> None:
        pass

    def follow(self, side, _quads) -> Future:
        numpy.savez(side.path(FOLLOWED))
        done = Future()
        done.set_result(None)
        return done

    def held(self, lay, follow, _following) -> str:
        lay(1.0, PLAIN)
        follow()
        return FOLLOWED


def made(tmp_path, monkeypatch, room: float, guides: str = "") -> tuple[Twin, Recorder]:
    monkeypatch.setattr(PartRun, "rebuilt", lambda *_: _Nothing())
    for name in ("layout", "traced", "place_calmest"):
        monkeypatch.setattr(PartRun, name, lambda *_: None)
    recorder = Recorder(tmp_path, room)
    run = PartRun(recorder, None, tmp_path, lambda: False, Idle([recorder]))
    asked = Asked(dense=100, side=50, final=0, sizes=(), guides=lambda: guides)

    sides = TwinRun(run, recorder, asked, lambda _: None, Corners())
    twin, _ = sides.made(Twin(0.0, 0.0, numpy.zeros(1, dtype=bool)), None, None)
    sides.held(twin.side)
    return twin, recorder


class _Nothing:
    vertices = triangles = ()


def test_made_keeps_the_side_with_the_fewest_flaws(tmp_path, monkeypatch):
    twin, recorder = made(tmp_path, monkeypatch, room=100)

    assert twin.side == -1
    assert [step[2] for step in recorder.steps if step[0] == "divide"] == ["-1", "-1"]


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
