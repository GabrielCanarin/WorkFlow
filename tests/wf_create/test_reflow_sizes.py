import numpy
import pytest
from quad_sheets import quad_sheet
from surface_shapes import flat

from wf_create.core.heat import RELIEF_HEIGHTS
from wf_create.reflow.rows.widths import wanted_widths
from wf_create.reflow.sizes import Sizes
from wf_create.runtime.heat import Strokes
from wf_create.services.surface_grid import Grid

pytestmark = pytest.mark.blender

SIDE = 30


def sizes_of(
    folder, paint, detail: float = 0.5, heat=lambda x: 0 * x + 0.5
) -> tuple[Sizes, numpy.ndarray]:
    # On a level sheet. heat: what the engine finds along x, neither hot nor cold at first.
    points, triangles = flat(SIDE, SIDE)
    levels = numpy.tile(heat(points[:, 0])[:, None], len(RELIEF_HEIGHTS))
    numpy.savez(folder / "heat.npz", points=points, triangles=triangles, levels=levels)
    up = numpy.tile((0.0, 0.0, 1.0), (len(points), 1))
    strokes = Strokes(up, paint(points), points)
    return Sizes.of((points, triangles), folder / "heat.npz", strokes, detail, 0.5), points


def halves_painted(points: numpy.ndarray) -> numpy.ndarray:
    # Hot on the left, cold on the right, and nothing between.
    x = points[:, 0]
    return numpy.stack(((x < 10) | (x > 20), x < 10), axis=1).astype(float)


def test_sizes_are_smaller_where_it_is_hot_and_larger_where_it_is_cold(tmp_path):
    sizes, points = sizes_of(tmp_path, halves_painted)

    (_, growth, _), x = sizes.at(points), points[:, 0]
    assert (growth[x < 10] < -0.1).all()
    assert (growth[x > 20] > 0.1).all()
    assert (growth[(x >= 10) & (x <= 20)] == 0).all()


def test_sizes_of_a_mesh_that_keeps_every_quad_alike_do_not_change(tmp_path):
    sizes, points = sizes_of(tmp_path, halves_painted, detail=0.0)

    assert all((each == 0).all() for each in sizes.at(points))


def test_wanted_widths_keep_what_was_painted(tmp_path):
    points, quads = quad_sheet(SIDE, SIDE)
    grid = Grid.of(quads, len(points))
    sizes, _ = sizes_of(tmp_path, halves_painted)

    plain = wanted_widths(points, grid, 1.0, None).lengths
    painted = wanted_widths(points, grid, 1.0, None, sizes).lengths

    x = points[grid.pairs].mean(axis=1)[:, 0]
    assert plain == pytest.approx(numpy.ones(len(plain)))
    assert painted[x < 9].mean() < 0.9
    assert painted[x > 21].mean() > 1.1


def test_wanted_widths_of_a_mesh_painted_all_over_stay_alike(tmp_path):
    # Over a map that goes from cold to hot, which the engine has evened out already.
    everywhere = lambda points: numpy.ones((len(points), 2))  # noqa: E731
    sizes, _ = sizes_of(tmp_path, everywhere, heat=lambda x: x / SIDE)
    points, quads = quad_sheet(SIDE, SIDE)
    grid = Grid.of(quads, len(points))

    lengths = wanted_widths(points, grid, 1.0, None, sizes).lengths

    assert lengths.max() / lengths.min() == pytest.approx(1, abs=0.02)
    assert lengths.mean() < 0.9
