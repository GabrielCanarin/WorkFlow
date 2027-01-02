from itertools import pairwise

import numpy
import pytest
import surface_shapes as shapes
from bent_sheets import bent
from reflow_shapes import straight
from reflow_tubes import RADIUS, open_tube, ring_at

from wf_create.core.mirror import Plane
from wf_create.reflow.cuts.bands import band_between, laid
from wf_create.reflow.cuts.chart import Chart
from wf_create.reflow.cuts.patches import around, filled, patch_in
from wf_create.reflow.cuts.rail import Rail
from wf_create.reflow.quad_mesh import QuadMesh, edge_uses
from wf_create.services.polylines import Line, point_tree, reflected
from wf_create.services.surface_gaps import border_loops
from wf_create.services.surface_topology import corner_shape, halves

pytestmark = pytest.mark.blender

MIDDLE = Plane(0, 0.0)


def sheet(across: int, along: int, finer: int = 4) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The middle of its first side is in the origin.
    points, triangles = shapes.flat(across * finer, along * finer)
    return points / finer - (across / 2, 0, 0), triangles


def rim(across: int, along: int) -> list[Line]:
    left, right = -across / 2, across / 2
    corners = [(left, 0, 0), (right, 0, 0), (right, along, 0), (left, along, 0), (left, 0, 0)]
    return [straight(*ends) for ends in pairwise(corners)]


def disc(radius: float = 3.0) -> tuple[numpy.ndarray, numpy.ndarray]:
    points, triangles = shapes.flat(24, 24)
    square = points / 12 - (1, 1, 0)
    out = numpy.abs(square[:, :2]).max(axis=1)
    length = numpy.maximum(numpy.linalg.norm(square[:, :2], axis=1), 1e-9)
    return square * (out / length)[:, None] * radius, triangles


def made(surface, lines: list[Line], mirror: Plane | None = None) -> QuadMesh | None:
    patch = patch_in(*surface, lines, 1.0, mirror)
    if patch is None:
        return None
    counts = [max(2 * round(line.length / 2), 2) for line in lines]
    sides = [Rail.of(line, 1.0).evenly(count) for line, count in zip(lines, counts, strict=True)]
    return filled(patch, around(patch, sides, lines))


def squareness(mesh: QuadMesh) -> numpy.ndarray:
    return corner_shape(mesh.points[mesh.quads])[1].min(axis=1)


def test_a_rectangle_is_filled_with_squares():
    mesh = made(sheet(6, 4), rim(6, 4))

    assert len(mesh.quads) == 24
    assert squareness(mesh).min() > 0.95
    assert len(border_loops(mesh.quads)) == 1


def test_a_disc_has_no_folded_quad_and_its_corners_are_folded_in():
    mesh = made(disc(), [ring_at(0, 3.0)])

    assert squareness(mesh).min() > 0.4
    assert (edge_uses(mesh.quads)[1] <= 2).all()
    # A vertex with one quad would be flat there.
    (border,) = border_loops(mesh.quads)
    assert (numpy.bincount(mesh.quads.ravel())[border] >= 2).all()


def test_a_bent_piece_is_filled_on_the_surface():
    points, triangles = sheet(8, 4)
    surface = bent(points, 1.0), triangles
    lines = [Line(bent(line.points, 1.0)) for line in rim(8, 4)]

    mesh = made(surface, lines)

    assert point_tree(surface[0]).nearest(mesh.points)[1].max() < 0.2
    assert squareness(mesh).min() > 0.5


def test_a_piece_over_the_mirror_is_alike_on_both_sides():
    surface, (low, right, high, _) = sheet(6, 4), rim(6, 4)

    mesh = made(surface, [low, right, high], MIDDLE)

    away = point_tree(mesh.points).nearest(reflected(mesh.points, MIDDLE))[1]
    assert away.max() < 0.02


def test_a_large_piece_has_rows_of_its_own():
    assert patch_in(*sheet(14, 12), rim(14, 12), 1.0, None) is None


@pytest.mark.parametrize(("height", "is_patch"), [(1.5, True), (8.0, False)])
def test_a_piece_that_sticks_out_past_the_grid_is_no_patch(height, is_patch):
    # A hand on the wrist it was cut off at.
    points, triangles = disc()
    out = numpy.linalg.norm(points[:, :2], axis=1)
    points[:, 2] = height * (1 - out / 3.0)

    assert (patch_in(points, triangles, [ring_at(0, 3.0)], 1.0, None) is not None) is is_patch


def test_a_piece_with_a_hole_is_no_patch():
    tube = open_tube()

    lines = [ring_at(0), ring_at(24)]
    assert patch_in(tube.points, halves(tube.quads), lines, 3.0, None) is None


def test_around_is_nothing_where_the_sides_do_not_meet():
    surface, lines = sheet(6, 4), rim(6, 4)
    patch = patch_in(*surface, lines, 1.0, None)
    sides = [line.points for line in lines]

    assert around(patch, [sides[0], sides[1] + (1, 0, 0), *sides[2:]], lines) is None


def test_a_strip_knows_the_cuts_along_it():
    patch = patch_in(*sheet(12, 2), rim(12, 2), 1.0, None)

    assert patch.along == (0, 2)


def test_chart_places_keep_their_order_on_a_bent_piece():
    points, triangles = sheet(8, 4)
    chart = Chart.of(bent(points, 1.0), triangles)
    sides = [Rail.of(line, 1.0).evenly(4)[:-1] for line in rim(8, 4)]
    flat = numpy.concatenate(sides)[:, :2]
    wanted = numpy.array([(x, 2.0) for x in (-3.0, -1.0, 1.0, 3.0)])

    places = chart.places(bent(numpy.concatenate(sides), 1.0), flat, wanted)

    unbent = places[:, 0] - places[:, 2]
    assert (numpy.diff(unbent) > 0).all()
    assert places[:, 1] == pytest.approx(2.0, abs=0.3)


def test_band_between_two_rings_is_as_many_rows_as_fit():
    tube = open_tube(rows=3)
    lines = [ring_at(0), ring_at(3)]

    band = band_between(tube.points, halves(tube.quads), lines, 1.0, None)

    mesh = laid(band, *(Rail.of(line, 1.0).evenly(16) for line in lines))
    assert band.rows == 3
    assert len(mesh.quads) == 48
    assert squareness(mesh).min() > 0.95
    assert numpy.linalg.norm(mesh.points[:, :2], axis=1) == pytest.approx(RADIUS, abs=0.1)


def test_band_between_rings_with_something_that_sticks_out_is_nothing():
    tube = open_tube(rows=3)
    points = tube.points.copy()
    tip = int(numpy.linalg.norm(points - (RADIUS, 0, 1), axis=1).argmin())
    points[tip, 0] += 8

    lines = [ring_at(0), ring_at(3)]
    assert band_between(points, halves(tube.quads), lines, 1.0, None) is None


def test_band_between_rings_far_apart_is_nothing():
    tube = open_tube()

    lines = [ring_at(0), ring_at(24)]
    assert band_between(tube.points, halves(tube.quads), lines, 1.0, None) is None
