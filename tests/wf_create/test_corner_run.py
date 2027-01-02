from concurrent.futures import Future

import numpy
import pytest

from wf_create.runtime.beside import Beside
from wf_create.runtime.corner_run import FIRM, FIRM_FEWER, FOLLOWED, PLAIN, CornerRun
from wf_create.runtime.programs import ProgramCancelled, ProgramError
from wf_create.runtime.retopology_part import Idle, PartRun


class Recorder:
    # Takes the steps down. The thinner rows add a fifth to the quads.
    def __init__(self, work, better: bool) -> None:
        self.steps, self._work, self._better = [], work, better

    def run(self, arguments, _cancelled) -> None:
        self.steps.append(arguments[0])
        *_, plain, output = arguments
        if arguments[0] == "reinforce":
            fifth = round(1.2 * count(self._work / plain))
            save_quads(self._work / output, min(int(arguments[1]), fifth))
        elif arguments[0] == "choose":
            numpy.save(self._work / output, self._better)
        elif arguments[0] == "finish":
            self.best = plain


def save_quads(path, quads: int) -> None:
    numpy.savez(path, quads=numpy.zeros((quads, 4)))


def count(path) -> int:
    with numpy.load(path) as mesh:
        return len(mesh["quads"])


def done() -> Future:
    future = Future()
    future.set_result(None)
    return future


def held(tmp_path, *, asked=None, better=True, close=False, **ways) -> tuple[str, Recorder]:
    # `ways`: what lays the plain quads, what makes those that follow the corners, and when.
    recorder = Recorder(tmp_path, better)
    run = PartRun(recorder, None, tmp_path, lambda: False, Idle([recorder]))

    def lay(share, output) -> None:
        save_quads(tmp_path / output, round(share * 1_000))

    def followed() -> None:
        save_quads(tmp_path / FOLLOWED, 1_000)

    with Beside(run, recorder) as beside:
        corners = CornerRun(run, beside, asked, close=close)
        corners.read()
        best = corners.held(
            ways.get("lay", lay),
            ways.get("follow", followed),
            ways.get("following", done()),
        )
    return best, recorder


@pytest.mark.parametrize(("better", "best"), [(True, FOLLOWED), (False, FIRM)])
def test_held_finishes_the_quads_that_stay_on_the_corners(tmp_path, better, best):
    made, recorder = held(tmp_path, better=better)

    assert recorder.steps[-1] == "finish"
    assert recorder.best == best
    assert made not in {best, PLAIN}


def test_held_without_quads_that_follow_the_corners_gives_the_plain_ones(tmp_path):
    recorder = held(tmp_path, follow=lambda: None)[1]

    assert recorder.best == FIRM
    assert "choose" not in recorder.steps


def test_held_goes_on_when_the_quads_that_follow_the_corners_fail(tmp_path):
    def failing() -> None:
        raise ProgramError("No way.")

    assert held(tmp_path, follow=failing)[1].best == FIRM


def test_held_makes_room_for_the_thinner_rows_in_the_number_asked_for(tmp_path):
    _, recorder = held(tmp_path, asked=1_000, better=False)

    assert count(tmp_path / recorder.best) == pytest.approx(1_000, rel=0.01)


@pytest.mark.parametrize(("close", "quads"), [(False, 800), (True, 1_031)])
def test_held_lays_more_again_where_far_fewer_came_and_the_number_counts(tmp_path, close, quads):
    # Under nine tenths of what was asked for there is less room for the thinner rows.
    def lay(share, output) -> None:
        save_quads(tmp_path / output, round(share * (1_000 if share > 0.9 else 800)))

    recorder = held(tmp_path, asked=1_000, better=False, lay=lay, close=close)[1]

    assert count(tmp_path / recorder.best) == pytest.approx(quads, rel=0.01)


def test_held_adds_the_thinner_rows_to_what_the_shape_needs(tmp_path):
    held(tmp_path, better=False)

    assert count(tmp_path / FIRM) == 1_200


@pytest.mark.parametrize("following", ["ready", "last"])
def test_held_takes_the_count_that_was_asked_over_rows_that_stay_better(tmp_path, following):
    # As with narrow strips, which no share makes smaller.
    def lay(_share, output) -> None:
        save_quads(tmp_path / output, 1_050)

    waiting = done() if following == "ready" else Future()
    recorder = held(tmp_path, asked=1_000, better=False, lay=lay, following=waiting)[1]

    assert recorder.steps[-1] == "finish"
    assert recorder.best == FOLLOWED


def test_held_keeps_far_too_many_quads_when_nothing_else_has_fewer(tmp_path):
    def lay(_share, output) -> None:
        save_quads(tmp_path / output, 1_050)

    recorder = held(tmp_path, asked=1_000, lay=lay, follow=lambda: None)[1]

    assert recorder.best == FIRM_FEWER


def test_held_finishes_the_plain_quads_while_the_others_are_made(tmp_path):
    recorder = held(tmp_path, better=False, following=Future())[1]

    # Once, before anybody knows which are better.
    assert recorder.steps.index("finish") < recorder.steps.index("choose")
    assert recorder.steps.count("finish") == 1


@pytest.mark.parametrize(("asked", "share"), [(None, 1.0), (1_170, 1.0), (900, 0.765)])
def test_share_of_a_side_leaves_room_for_the_thinner_rows(tmp_path, asked, share):
    recorder = Recorder(tmp_path, better=False)
    run = PartRun(recorder, None, tmp_path, lambda: False, Idle([recorder]))
    side = run.inside("above")
    save_quads(side.path(PLAIN), 1_000)

    with Beside(run, recorder) as beside:
        corners = CornerRun(run, beside, asked)
        corners.on_side(side, 1)
        found = corners.share_of(side)

    assert found == pytest.approx(share)


# The second is a few more than the mesh may end with once it has all its thinner rows.
@pytest.mark.parametrize("share", [0.75, 0.79])
def test_held_lays_the_quads_once_when_the_share_is_known(tmp_path, share):
    laid = []

    def lay(share: float, output: str) -> None:
        laid.append(share)
        save_quads(tmp_path / output, round(share * 1_000))

    recorder = Recorder(tmp_path, better=False)
    run = PartRun(recorder, None, tmp_path, lambda: False, Idle([recorder]))
    with Beside(run, recorder) as beside:
        corners = CornerRun(run, beside, 900)
        corners.read()
        corners.held(lay, lambda: None, done(), share)

    assert laid == [share]
    assert count(tmp_path / FIRM) <= 1.04 * 900


def test_read_takes_the_corners_somebody_else_reads(tmp_path):
    recorder = Recorder(tmp_path, better=False)
    run = PartRun(recorder, None, tmp_path, lambda: False, Idle([recorder]))
    given = []

    with Beside(run, recorder) as beside:
        CornerRun(run, beside, None).read(lambda output, _cancelled: given.append(output.name))

    assert given == ["corners.npz"]
    assert recorder.steps == []


def test_beside_stops_its_step_when_the_rest_fails(tmp_path):
    class Waiting:
        def run(self, _arguments, cancelled) -> None:
            while not cancelled():
                pass
            raise ProgramCancelled("Cancelled.")

    run = PartRun(None, None, tmp_path, lambda: False, Idle([]))

    with pytest.raises(ProgramError), Beside(run, Waiting()) as beside:
        waiting = beside.later("corners", 0)
        raise ProgramError("Something else broke.")

    assert isinstance(waiting.exception(), ProgramCancelled)
