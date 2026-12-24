import collections

import pytest

from wf_create.core.quad_fillings import filled, fillings


def checked(lengths, filling):
    # The quads close the patch, keep its border as it was, and leave what the filling says.
    quads, added = filled(lengths, filling)
    around = sum(lengths)
    sides = collections.Counter(
        side for quad in quads for side in zip(quad, quad[1:] + quad[:1], strict=True)
    )
    assert max(sides.values()) == 1
    rim = {side for side in sides if side[::-1] not in sides}
    assert rim == {(place, (place + 1) % around) for place in range(around)}
    uses = collections.Counter(vertex for quad in quads for vertex in quad)
    corners = {sum(lengths[:side]) for side in range(len(lengths))}
    assert all(uses[place] == (1 if place in corners else 2) for place in range(around))
    inside = range(around, around + added)
    assert sum(uses[vertex] != 4 for vertex in inside) == filling.irregular
    assert all(uses[vertex] in {3, 4, 5} for vertex in inside)


@pytest.mark.parametrize(
    ("lengths", "irregular"),
    [
        ((3, 2, 3, 2), 0),
        ((2, 2, 2), 1),
        ((4, 3, 5), 1),
        ((2, 2, 2, 2, 2), 1),
        ((5, 4, 5, 4, 4), 1),
        ((3, 3), 2),
        ((4, 3, 3, 4), 2),
        ((6, 4, 4, 4), 2),
        ((4, 4, 4, 4, 4, 4), 2),
    ],
)
def test_fillings_leave_as_few_irregular_vertices_as_the_sides_allow(lengths, irregular):
    found = fillings(lengths)

    assert {filling.irregular for filling in found} == {irregular}
    for filling in found:
        checked(lengths, filling)


@pytest.mark.parametrize("lengths", [(5, 1, 2), (3, 2, 1, 2), (1, 1, 1, 1, 6)])
def test_fillings_are_none_when_the_sides_do_not_fit(lengths):
    assert fillings(lengths) == ()


def test_fillings_rejects_a_side_without_edges():
    with pytest.raises(ValueError, match="0"):
        fillings((2, 0, 2, 2))
