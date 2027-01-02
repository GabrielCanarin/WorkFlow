import math

import pytest

from wf_create.core.min_cut import Link, cheapest_cut


def test_cheapest_cut_takes_every_link_side_by_side():
    assert cheapest_cut([Link(0, 1, 5), Link(1, 0, 2)], 0, 1) == {0, 1}


def test_cheapest_cut_takes_the_cheapest_link_of_a_chain():
    assert cheapest_cut([Link(0, 1, 5), Link(1, 2, 2), Link(2, 3, 4)], 0, 3) == {1}


def test_cheapest_cut_weighs_one_dear_link_against_two_cheap_ones():
    # One link leads to a fork.
    fork = [Link(1, 2, 2), Link(1, 3, 2), Link(2, 4, 9), Link(3, 4, 9)]

    assert cheapest_cut([Link(0, 1, 3), *fork], 0, 4) == {0}
    assert cheapest_cut([Link(0, 1, 5), *fork], 0, 4) == {1, 2}


def test_cheapest_cut_goes_back_on_a_way_it_used():
    # The way first found, 0 1 2 3, takes the link between the two others.
    links = [Link(0, 1, 1), Link(1, 2, 1), Link(2, 3, 1), Link(0, 2, 1), Link(1, 3, 1)]

    assert len(cheapest_cut(links, 0, 3)) == 2


def test_cheapest_cut_of_what_is_apart_is_nothing():
    assert cheapest_cut([Link(0, 1, 5), Link(2, 3, 5)], 0, 3) == set()


@pytest.mark.parametrize("links", [[Link(0, 1, math.inf)], [Link(0, 1, 2), Link(0, 1, math.inf)]])
def test_there_is_no_cut_through_what_may_not_be_cut(links):
    assert cheapest_cut(links, 0, 1) is None


def test_cheapest_cut_goes_around_what_may_not_be_cut():
    assert cheapest_cut([Link(0, 1, math.inf), Link(1, 2, 7)], 0, 2) == {1}
