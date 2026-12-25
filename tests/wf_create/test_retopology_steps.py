import numpy
import pytest
from surface_shapes import cube

from wf_create.services.retopology_steps import clean, heat

pytestmark = pytest.mark.blender


@pytest.fixture
def ridged(tmp_path):
    # A box with a thin mark on top, too short for a corner, as the clean step leaves it.
    box = cube(120)
    top = (box.points[:, 2] == 1) & (numpy.abs(box.points[:, :2]) < (0.01, 0.3)).all(axis=1)
    points = box.points + top[:, None] * (0, 0, 0.03)
    given = tmp_path / "surface.npz"
    numpy.savez(given, points=points, triangles=box.triangles, planes=numpy.empty((0, 3)))
    clean(6_000, str(given), str(tmp_path / "clean.npz"))
    with numpy.load(tmp_path / "clean.npz") as cleaned:
        return dict(cleaned)


def test_clean_keeps_the_shape_with_and_without_its_relief(ridged):
    middle = (numpy.abs(ridged["detailed"][:, :2]) < (0.02, 0.25)).all(axis=1)
    top = middle & (ridged["detailed"][:, 2] > 0.9)

    kept, left = (ridged[name][top, 2].max() - 1 for name in ("detailed", "points"))
    assert kept == pytest.approx(0.03, abs=0.004)
    assert left < 0.6 * kept


def test_heat_reads_the_shape_with_its_relief(ridged, tmp_path):
    whole = {"points": ridged["detailed"], "triangles": ridged["triangles"]}
    numpy.savez(tmp_path / "both.npz", **ridged)
    numpy.savez(tmp_path / "whole.npz", **whole)

    for name in ("both", "whole"):
        heat(0, str(tmp_path / f"{name}.npz"), str(tmp_path / f"{name}_heat.npz"))

    with (
        numpy.load(tmp_path / "both_heat.npz") as both,
        numpy.load(tmp_path / "whole_heat.npz") as alone,
    ):
        assert both["levels"] == pytest.approx(alone["levels"])


def test_clean_finds_the_corners_and_leaves_the_shape_as_it_is_there(tmp_path):
    box = cube(60)
    given = tmp_path / "surface.npz"
    numpy.savez(given, points=box.points, triangles=box.triangles, planes=numpy.empty((0, 3)))

    clean(6_000, str(given), str(tmp_path / "clean.npz"))

    with numpy.load(tmp_path / "clean.npz") as cleaned:
        corners, points, detailed = (
            cleaned[name] for name in ("corner_points", "points", "detailed")
        )
        assert len(cleaned["corner_ends"]) == len(cleaned["corner_closed"]) > 0
    assert numpy.median(numpy.sort(numpy.abs(corners), axis=1)[:, 1:]) > 0.9
    on_edge = numpy.sort(numpy.abs(detailed), axis=1)[:, 1] > 0.97
    assert points[on_edge] == pytest.approx(detailed[on_edge], abs=2e-3)
