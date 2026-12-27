import pytest

from wf_create.core.quads import (
    TriangleMesh,
    border_length,
    border_sides,
    dense_quads,
    edge_scale,
    input_triangles,
    kept_quads,
    laid_quads,
    needed_quads,
    plain_triangles,
    quad_size,
    setup_text,
    surface_faces,
)

SQUARE = TriangleMesh(((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0)), ((0, 1, 2), (0, 2, 3)))


@pytest.mark.parametrize(
    ("target", "faces"), [(1_000, 20_000), (12_000, 72_000), (1_000_000, 160_000)]
)
def test_surface_faces_follow_the_target_between_the_limits(target, faces):
    assert surface_faces(target) == faces


@pytest.mark.parametrize(
    ("target", "dense"),
    [(500, 12_000), (2_500, 12_000), (10_000, 20_000), (30_000, 40_000), (50_000, 50_000)],
)
def test_dense_quads_give_enough_to_choose_from_between_the_limits(target, dense):
    assert dense_quads(target) == dense


@pytest.mark.parametrize(("target", "laid"), [(2_000, 5_000), (6_000, 12_000)])
def test_laid_quads_leave_few_to_take_out_again(target, laid):
    assert laid_quads(12_000, target) == laid


def test_laid_quads_of_nothing_are_refused():
    with pytest.raises(ValueError, match="must be positive"):
        laid_quads(12_000, 0)


def test_dense_quads_without_a_target_are_the_fewest():
    assert dense_quads(None) == 12_000


@pytest.mark.parametrize(
    ("bend", "area", "parts", "needed"),
    [
        (20, 1, 1, 3_000),
        (40, 4, 1, 3_000),
        (10, 0.5, 2, 1_500),
        (1, 1, 1, 1_000),
        (90, 1, 1, 6_000),
    ],
)
def test_needed_quads_follow_the_bends_between_the_limits(bend, area, parts, needed):
    assert needed_quads(bend, area, parts) == needed


def test_needed_quads_without_area_raises():
    with pytest.raises(ValueError, match="0"):
        needed_quads(1.0, 0.0)


@pytest.mark.parametrize("target", [0, -5])
def test_surface_faces_target_without_quads_raises(target):
    with pytest.raises(ValueError, match=str(target)):
        surface_faces(target)


def test_border_length_goes_around_the_outside():
    assert border_length(SQUARE) == pytest.approx(8)


def test_border_sides_are_the_ones_of_a_single_triangle():
    assert border_sides(SQUARE) == ((1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 2))


def test_quad_size_is_the_side_of_one_of_the_quads_that_cover_the_area():
    assert quad_size(400.0, 100) == 2.0


def test_input_triangles_leave_the_engine_more_than_it_keeps():
    assert input_triangles(12_000) == 120_000


@pytest.mark.parametrize("target", [0, -5])
def test_edge_scale_target_without_quads_raises(target):
    with pytest.raises(ValueError, match=str(target)):
        edge_scale(SQUARE, target)


def test_triangle_mesh_without_triangles_raises():
    with pytest.raises(ValueError, match="no triangles"):
        TriangleMesh(((0, 0, 0),), ())


def test_edge_scale_is_the_quad_side_over_the_mean_edge():
    mean_edge = (2 + 2 + 8**0.5) / 3

    assert edge_scale(SQUARE, 4) == pytest.approx(1 / mean_edge)


def test_edge_scale_flat_mesh_without_area_raises():
    line = TriangleMesh(((0, 0, 0), (1, 0, 0), (2, 0, 0)), ((0, 1, 2),))

    with pytest.raises(ValueError, match="area"):
        edge_scale(line, 4)


def test_setup_text_fills_the_scale():
    assert setup_text("alpha 1\nscaleFact {scale}\n", 0.5) == "alpha 1\nscaleFact 0.500000\n"


def test_kept_quads_grow_with_the_share_that_has_lines():
    assert kept_quads(0.0, 12_000, 2_000) == 2_000
    assert 2_000 < kept_quads(0.2, 12_000, 2_000) < kept_quads(1.0, 12_000, 2_000) < 12_000


def test_kept_quads_are_never_fewer_than_needed():
    assert kept_quads(0.5, 1_000, 5_000) == 5_000


@pytest.mark.parametrize(
    ("dense", "triangles"), [(1_000, 80_000), (18_000, 120_000), (100_000, 266_666)]
)
def test_plain_triangles_follow_the_quads_up_to_the_limit_of_the_engine(dense, triangles):
    assert plain_triangles(dense) == triangles
