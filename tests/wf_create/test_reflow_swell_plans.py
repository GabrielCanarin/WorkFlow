import math

import numpy
import pytest
from reflow_rings import QUAD, rows

from wf_create.reflow.guides.form import Form, Kind
from wf_create.reflow.limbs.faces import Faces
from wf_create.reflow.rings.areas import Area, Areas
from wf_create.reflow.rings.swell_plans import MOST_PLANS, SwellLine, SwellPlans

COUNT = 12
MIDDLE = COUNT * QUAD / 2


def form_of(radius: float, around: float | None = None) -> Form:
    turn = numpy.arange(48) * math.tau / 48
    line = numpy.stack((numpy.cos(turn), numpy.sin(turn), 0 * turn), axis=1) * radius * QUAD
    up = numpy.array([0, 0, 1.0])
    around = around or radius * math.tau
    return Form(Kind.SOFT, numpy.zeros(3), up, line, numpy.ones(48), around, 1.0, False)


def areas_of(start: list[int], reach: float) -> tuple[list[Area], numpy.ndarray]:
    mesh = rows(COUNT)
    flat = mesh.points[:, :2] - MIDDLE
    away = numpy.linalg.norm(flat[mesh.quads].mean(axis=1), axis=1)
    areas = Areas(Faces(mesh.quads), len(mesh.points), away < reach * QUAD)
    return areas.grown_from(start), flat


def middle_block(half: int) -> list[int]:
    way = range(COUNT // 2 - half, COUNT // 2 + half)
    return [i * COUNT + j for i in way for j in way]


def plans_of(form: Form, lies: float = 0.0) -> SwellPlans:
    return SwellPlans(form, SwellLine.of(form, form.ring[:, :2]), QUAD, lies)


@pytest.mark.parametrize("turn", [0.0, 3.0, -3.1, 1.2])
def test_line_is_read_at_any_angle(turn):
    form = form_of(4)
    form.hold[:] = numpy.linspace(0, 1, 48)

    line = SwellLine.of(form, form.ring[:, :2])

    angles = numpy.array([turn, turn + math.tau])
    assert line.radius(angles) == pytest.approx([4 * QUAD] * 2, rel=0.01)
    assert line.hold(angles)[0] == pytest.approx(line.hold(angles)[1])


def test_best_gives_the_likeliest_plan_first():
    areas, flat = areas_of(middle_block(1), 5)

    plans = plans_of(form_of(4)).best(areas, flat, None)

    prices = [plan.price for plan in plans]
    assert prices == sorted(prices)
    assert len(plans) <= MOST_PLANS
    assert {plan.rings for plan in plans} >= {1, 2}
    assert plans[0].rings == 2


def test_best_follows_a_line_that_is_longer_one_way():
    areas, flat = areas_of(middle_block(1), 5.5)
    form = form_of(4)
    form.ring[:] *= [1.4, 0.8, 1]

    best = plans_of(form).best(areas, flat, None)[0]

    along, aside = numpy.ptp(flat[best.area.loop], axis=0)
    assert along > 1.5 * aside


def test_best_keeps_few_plans_of_one_opening():
    areas, flat = areas_of(middle_block(3), 4)

    plans = plans_of(form_of(4)).best(areas[:1], flat, None)

    count = [sum(plan.rings == rings for plan in plans) for rings in (1, 2, 3)]
    assert count == [2, 2, 2]


def test_best_lays_the_field_as_the_rows_round_it_run():
    areas, flat = areas_of(middle_block(3), 4)

    (straight, *_), (turned, *_) = (
        plans_of(form_of(4), lies).best(areas[:1], flat, None) for lies in (0, math.pi / 4)
    )

    assert straight.price < turned.price


def test_best_finds_nothing_in_an_area_that_is_too_small():
    areas, flat = areas_of(middle_block(1), 0.9)

    assert plans_of(form_of(4)).best(areas, flat, None) == []


def test_best_takes_only_fields_that_are_alike_on_both_sides():
    areas, flat = areas_of(middle_block(3), 4)
    loop = flat[areas[0].loop]
    twins = numpy.linalg.norm((loop * [-1, 1])[:, None] - loop[None], axis=2).argmin(axis=1)

    plans = plans_of(form_of(4)).best(areas[:1], flat, [twins])

    assert plans
    for plan in plans:
        along = len(loop) // 2 - plan.across
        corners = plan.shift + numpy.cumsum([0, plan.across, along, plan.across])
        corners %= len(loop)
        assert sorted(twins[corners]) == sorted(corners)
