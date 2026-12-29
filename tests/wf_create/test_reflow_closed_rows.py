import numpy
import pytest
from quad_doubles import needs_engine
from reflow_sleeves import neck
from reflow_tubes import COLUMNS

from wf_create.reflow.limbs.closed_rows import FAR, NEAR, Prices, RowSearch

pytestmark = [pytest.mark.blender, needs_engine]


def even_prices(sleeve, quads=0.0) -> Prices:
    count = len(sleeve.vertices)
    worth = numpy.zeros(len(sleeve.quads)) + quads
    return Prices(worth, numpy.ones(count), numpy.zeros(count, dtype=bool), {})


def best(rows):
    return max(rows, key=lambda row: row.worth)


def heights(row) -> numpy.ndarray:
    return row.sleeve.chart.points[row.vertices][:, 2]


@pytest.mark.parametrize("end", [NEAR, FAR])
def test_rows_of_as_many_edges_as_columns_run_level(end):
    sleeve = neck()

    rows = RowSearch(sleeve, 1.0).rows([COLUMNS], even_prices(sleeve))[end][COLUMNS]

    row = best(rows)
    assert len(row.vertices) == COLUMNS
    assert numpy.ptp(heights(row)) == pytest.approx(0, abs=1e-6)
    assert row.worth == pytest.approx(0, abs=0.02)


@pytest.mark.parametrize("count", [COLUMNS + 2, COLUMNS + 4])
def test_rows_of_more_edges_leave_irregular_vertices(count):
    sleeve = neck()

    rows = RowSearch(sleeve, 1.0).rows([count], even_prices(sleeve))[NEAR][count]

    row = best(rows)
    assert len(set(row.vertices)) == count
    assert row.worth < -1


def test_rows_take_in_the_quads_that_are_worth_it():
    sleeve = neck()
    along = sleeve.middles_along
    ring = numpy.abs(along - along[numpy.abs(along - 12).argmin()]) < 0.4

    near, far = RowSearch(sleeve, 1.0).rows([COLUMNS], even_prices(sleeve, 0.1 * ring))

    first, last = best(near[COLUMNS]), best(far[COLUMNS])
    assert first.along < along[ring].min() < along[ring].max() < last.along
    assert first.worth + last.worth == pytest.approx(0.1 * ring.sum(), abs=0.05)


def test_rising_turns_once_round_from_the_first_vertex():
    sleeve = neck()
    row = best(RowSearch(sleeve, 1.0).rows([COLUMNS], even_prices(sleeve))[NEAR][COLUMNS])

    turns, along = row.rising

    assert numpy.diff(turns) == pytest.approx(numpy.full(COLUMNS - 1, 1 / COLUMNS), abs=2e-3)
    assert along == pytest.approx(numpy.full(COLUMNS, row.along), abs=0.05)
