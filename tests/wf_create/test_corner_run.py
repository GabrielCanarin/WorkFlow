import numpy
import pytest

from wf_create.runtime.beside import Beside
from wf_create.runtime.corner_run import FINISHED, FIRM, PLAIN, CornerRun
from wf_create.runtime.programs import ProgramCancelled, ProgramError
from wf_create.runtime.retopology_part import PartRun


class Recorder:
    # Takes the steps down. The thinner rows add a fifth to the quads.
    def __init__(self, work) -> None:
        self.steps, self._work = [], work

    def run(self, arguments, _cancelled) -> None:
        self.steps.append(arguments[0])
        *_, plain, output = arguments
        if arguments[0] == "reinforce":
            save_quads(self._work / output, round(1.2 * count(self._work / plain)))
        elif arguments[0] == "finish":
            self.best = plain


def save_quads(path, quads: int) -> None:
    numpy.savez(path, quads=numpy.zeros((quads, 4)))


def count(path) -> int:
    with numpy.load(path) as mesh:
        return len(mesh["quads"])


def laid(share: float) -> int:
    # Rows are taken out whole, so a few quads too many go with the last one.
    return 1_000 if share == 1 else round(0.97 * share * 1_000)


def held(tmp_path, *, asked=None) -> tuple[str, Recorder]:
    recorder = Recorder(tmp_path)
    run = PartRun(recorder, None, tmp_path, lambda: False)

    with Beside(run, recorder) as beside:
        corners = CornerRun(run, beside, asked)
        corners.read()
        best = corners.held(lambda share: save_quads(tmp_path / PLAIN, laid(share)))
    return best, recorder


def test_held_finishes_the_quads_with_the_thinner_rows(tmp_path):
    made, recorder = held(tmp_path)

    assert sorted(recorder.steps[:-1]) == ["corners", "reinforce"]
    assert recorder.steps[-1] == "finish"
    assert (made, recorder.best) == (FINISHED, FIRM)


def test_held_makes_room_for_the_thinner_rows_in_the_number_asked_for(tmp_path):
    held(tmp_path, asked=1_000)

    assert count(tmp_path / FIRM) == pytest.approx(1_000, rel=0.01)


def test_held_adds_the_thinner_rows_to_what_the_shape_needs(tmp_path):
    held(tmp_path)

    assert count(tmp_path / FIRM) == 1_200


def test_beside_stops_its_step_when_the_rest_fails(tmp_path):
    class Waiting:
        def run(self, _arguments, cancelled) -> None:
            while not cancelled():
                pass
            raise ProgramCancelled("Cancelled.")

    run = PartRun(None, None, tmp_path, lambda: False)

    with pytest.raises(ProgramError), Beside(run, Waiting()) as beside:
        waiting = beside.later("corners", 0)
        raise ProgramError("Something else broke.")

    assert isinstance(waiting.exception(), ProgramCancelled)
