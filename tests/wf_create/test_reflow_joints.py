from types import SimpleNamespace

import numpy
import pytest

from wf_create.reflow.tubes.joints import Joint, with_columns

pytestmark = pytest.mark.blender


def joint(edges: int = 20, high: int = 5) -> Joint:
    return Joint(list(range(edges)), 0.0, 40.0, 1.0, numpy.full(48, 2.5), 10, high)


def stretch(start: int, stop: int | None = None, widest: float = 1.0) -> SimpleNamespace:
    # A band with so many columns at its ends; without a stop it ends in a cap.
    rows = [
        None if count is None else SimpleNamespace(vertices=range(count)) for count in (start, stop)
    ]
    return SimpleNamespace(start=rows[0], stop=rows[1], quad=0.2, radii=numpy.array([widest]))


def test_with_columns_needs_no_joint_where_both_ends_have_as_many():
    assert with_columns(stretch(32, 32), []) == []
    assert with_columns(stretch(32, 30), []) is None


def test_with_columns_shares_out_the_columns_that_end():
    joints = with_columns(stretch(32, 40), [joint(), joint()])

    assert [each.given for each in joints] == [4, 4]
    assert [each.bottom - each.top for each in joints] == [4, 4]


def test_with_columns_makes_an_opening_lower_to_end_more():
    (after,) = with_columns(stretch(32, 40), [joint(high=5)])

    assert after.given == 8
    assert after.high < 5
    assert after.top >= 2
    assert 2 * after.high + after.top + after.bottom == 20


def test_with_columns_refuses_what_the_joints_cannot_take():
    assert with_columns(stretch(32, 60), [joint()]) is None
    assert with_columns(stretch(32, 33), [joint()]) is None


def test_with_columns_leaves_every_opening_a_row():
    joints = with_columns(stretch(32, 52), [joint(26, high=10), joint(8, high=1)])

    assert min(each.high for each in joints) == 1
    assert sum(each.given for each in joints) == 20


def test_with_columns_ends_no_more_than_a_cap_needs():
    # Once round the widest place there are 31 quads.
    (narrow,) = with_columns(stretch(32), [joint()])
    (wide,) = with_columns(stretch(16), [joint()])

    assert narrow.given <= 0
    assert wide.given == 4


def test_outline_goes_once_round_the_foot():
    turns, places = joint().outline(0.2, 0.05)

    x, y = turns / 0.2, (places - 40) * 0.05 / 0.2
    assert len(turns) == 20
    assert numpy.hypot(x, y) == pytest.approx(2.5)
    assert numpy.diff(numpy.unwrap(numpy.arctan2(y, x))).min() > 0
