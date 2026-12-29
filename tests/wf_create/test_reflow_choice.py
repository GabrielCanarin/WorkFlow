import numpy
import pytest
from quad_doubles import needs_engine
from reflow_sleeves import closed_row, neck
from reflow_tubes import COLUMNS

from wf_create.reflow.limbs import choice
from wf_create.reflow.limbs.choice import Work, best_ends
from wf_create.reflow.limbs.crossings import LinePlaces

pytestmark = [pytest.mark.blender, needs_engine]


def work_on(sleeve, irregular=()) -> Work:
    count = len(sleeve.vertices)
    marks = numpy.zeros(count, dtype=bool)
    marks[list(irregular)] = True
    return Work(sleeve, numpy.ones(count), marks, LinePlaces.none())


def at_height(sleeve, height: float) -> int:
    return int(numpy.abs(sleeve.chart.points[:, 2] - height).argmin())


def rows_found(monkeypatch, near, far) -> None:
    # Stands in for the search with these rows.
    class Found:
        def __init__(self, *_: object) -> None:
            pass

        def rows(self, *_: object) -> list[dict]:
            return [{COLUMNS: near}, {COLUMNS: far}]

    monkeypatch.setattr(choice, "RowSearch", Found)


def test_best_ends_lie_round_the_irregular_vertices():
    sleeve = neck()
    irregular = [at_height(sleeve, 8.0), at_height(sleeve, 15.0)]

    ends = best_ends([work_on(sleeve, irregular)], range(12, 21), 1.0)

    along = sleeve.chart.along[irregular]
    assert ends.columns == COLUMNS
    assert ends.near[0].along < along.min() < along.max() < ends.far[0].along


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_best_ends_are_found_where_the_quads_are_long():
    ends = best_ends([work_on(neck(longer=4.0))], range(12, 21), 1.0)

    assert ends.columns == COLUMNS


def test_best_ends_with_counts_that_fit_nowhere_are_none():
    assert best_ends([work_on(neck())], [6 * COLUMNS], 1.0) is None


@pytest.mark.parametrize("order", [1, -1])
def test_best_ends_do_not_depend_on_the_order_of_the_rows(order, monkeypatch):
    # The longer one is worth a little less for its rows and more with its length.
    sleeve = neck()
    far = [closed_row(sleeve, 14.0, worth=5.1), closed_row(sleeve, 4.0, worth=5.0)][::order]
    rows_found(monkeypatch, [closed_row(sleeve, 20.0, worth=5.0)], far)

    ends = best_ends([work_on(sleeve)], [COLUMNS], 1.0)

    assert ends.far[0].worth == 5.0


def test_best_ends_of_both_sides_get_the_same_count(monkeypatch):
    sleeve = neck()
    near = [closed_row(sleeve, 20.0, 1), closed_row(sleeve, 19.0, 3), closed_row(sleeve, 12.0, 9)]
    rows_found(monkeypatch, near[:2], [closed_row(sleeve, 4.0)])

    ends = best_ends([work_on(sleeve), work_on(sleeve)], [COLUMNS], 1.0)

    assert [row.worth for row in ends.near] == [3, 3]
