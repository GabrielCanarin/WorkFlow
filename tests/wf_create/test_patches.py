import math

from wf_create.core.patches import with_enough_corners
from wf_create.core.quads import TriangleMesh

SIDES = 12


def _wheel():
    # A disc of slices around its last vertex, inside a wider ring.
    inner = [_on_circle(step, 1.0) for step in range(SIDES)]
    outer = [_on_circle(step, 2.0) for step in range(SIDES)]
    slices, ring = [], []
    for step in range(SIDES):
        after = (step + 1) % SIDES
        slices.append((2 * SIDES, step, after))
        ring += [(step, SIDES + step, SIDES + after), (step, SIDES + after, after)]
    mesh = TriangleMesh((*inner, *outer, (0.0, 0.0, 0.0)), (*slices, *ring))
    return mesh, [0] * len(slices) + [1] * len(ring)


def _on_circle(step, radius):
    turn = 2 * math.pi * step / SIDES
    return (radius * math.cos(turn), radius * math.sin(turn), 0.0)


def test_a_patch_with_two_corners_gets_a_third_one_between_them():
    mesh, patches = _wheel()

    disc, _ = with_enough_corners(mesh, patches, [(0, 4), (0, 1, 2)])

    assert disc == (0, 4, 8)


def test_a_corner_marked_twice_counts_once():
    mesh, patches = _wheel()

    disc, _ = with_enough_corners(mesh, patches, [(0, 4, 0), (0, 1, 2)])

    assert disc == (0, 4, 8)


def test_a_patch_with_enough_corners_stays_as_it_is():
    mesh, patches = _wheel()
    corners = [(0, 3, 6, 9), (0, 1, 2)]

    assert with_enough_corners(mesh, patches, corners) == corners


def test_a_patch_whose_border_has_two_pieces_stays_as_it_is():
    mesh, patches = _wheel()

    _, ring = with_enough_corners(mesh, patches, [(0, 4, 8), (0, 4)])

    assert ring == (0, 4)
