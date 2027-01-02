import numpy
import pytest

from wf_create.reflow.cuts.drift import Change, Stretch, changes


def crowded(count: int, more: int) -> numpy.ndarray:
    # Around a cut of that length, with so many more in the first half and fewer in the other.
    half = count // 2
    first = numpy.arange(half + more) / (half + more) * half
    return numpy.concatenate((first, half + numpy.arange(half - more) / (half - more) * half))


def apart(own: numpy.ndarray, goal: numpy.ndarray, found: list[Change], length: float) -> float:
    # How far the two run apart at most once the changes are made, in vertices.
    def counted(places: numpy.ndarray, at: numpy.ndarray) -> numpy.ndarray:
        around = numpy.concatenate((places - length, places, places + length))
        return numpy.interp(at, around, numpy.arange(len(around)))

    at = numpy.linspace(0, length, 400)
    drift = counted(goal, at) - counted(own, at)
    for change in found:
        drift -= numpy.where(at > change.along, 2 if change.wider else -2, 0)
    return float(numpy.ptp(drift)) / 2


def test_changes_are_none_where_both_run_alike():
    own = numpy.arange(40.0)

    assert changes(own, own + 0.4, Stretch(0, 40), 40) == []


def test_changes_make_up_for_a_crowded_half():
    own, goal = numpy.arange(40.0), crowded(40, 4)

    found = changes(own, goal, Stretch(0, 40), 40)

    assert [change.wider for change in found].count(True) == len(found) / 2
    assert all(change.along < 20 for change in found if change.wider)
    assert apart(own, goal, [], 40) == pytest.approx(2, abs=0.1)
    assert apart(own, goal, found, 40) < 1.1


@pytest.mark.parametrize("more", [-4, 2, 6])
def test_changes_give_as_many_as_the_other_has(more):
    own, goal = numpy.arange(40.0), numpy.arange(40 + more) * 40 / (40 + more)

    found = changes(own, goal, Stretch(0, 40), 40)

    assert sum(2 if change.wider else -2 for change in found) == more


def test_changes_from_mirror_to_mirror_may_be_one_there():
    own, goal = numpy.linspace(0, 20, 21), numpy.linspace(0, 20, 22)

    found = changes(own, goal, Stretch(0, 20, from_mirror=True, to_mirror=True))

    assert [(change.wider, change.on_mirror) for change in found] == [(True, True)]


def test_changes_from_mirror_to_mirror_go_on_past_the_start_of_the_ring():
    own, goal = numpy.arange(40.0), (crowded(40, 4) - 10) % 40

    found = changes(own, goal, Stretch(30, 50, from_mirror=True, to_mirror=True), 40)

    assert sum(1 if change.wider else -1 for change in found) != 0
    assert all(30 <= change.along <= 50 for change in found)


def test_changes_between_two_ends_leave_the_first_one():
    own, goal = numpy.linspace(0, 20, 21), numpy.linspace(0, 20, 25)

    found = changes(own, goal, Stretch(0, 20))

    assert [change.wider for change in found] == [True, True]
    assert not any(change.on_mirror for change in found)
