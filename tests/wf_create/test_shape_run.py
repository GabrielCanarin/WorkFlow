import sys

import numpy
import pytest
from surface_shapes import cube, ring

from wf_create.core.mirror import Plane
from wf_create.runtime.programs import GeometryWorker, ProgramError
from wf_create.runtime.shape_run import ShapeRun, sides_alike

BLENDER = (sys.executable,)


@pytest.fixture
def shape_run(tmp_path):
    with (
        GeometryWorker(BLENDER, tmp_path) as other,
        ShapeRun(BLENDER, tmp_path / "ação", other, lambda: False) as run,
    ):
        yield run


def test_shape_run_makes_the_surface_its_corners_and_its_twin(shape_run):
    surface = ring(48, 24)

    shape_run.begin(surface.points, surface.triangles, (), 1_000)
    shape = shape_run.clean(1_000)
    clean = shape.file.result()
    corners = shape_run.corners(clean, shape.dense_quads).result()
    twin = shape_run.twin(clean, shape, 1_000).result()

    with numpy.load(clean) as found:
        assert {"points", "triangles", "detailed"} <= set(found)
    with numpy.load(corners) as found:
        assert "corner_ends" in found
    assert sides_alike(twin)
    assert shape.needed == shape_run.needed > 0
    assert not shape.rich


def test_shape_run_begins_again_when_more_quads_show_smaller_forms(shape_run):
    box = cube(12)

    # Nobody said how many, so it begins with the plain surface.
    shape_run.begin(box.points, box.triangles, (), None)
    shape = shape_run.clean(10_000)

    assert shape.rich
    assert shape.dense_quads == 40_000
    with numpy.load(shape.file.result()) as found:
        assert len(found["points"])


def test_shape_run_with_a_known_mirror_compares_nothing(shape_run):
    box = cube(6)
    shape_run.begin(box.points, box.triangles, (Plane(1, 0.25),), 500)
    shape = shape_run.clean(500)

    along_y = shape_run.twin(shape.file.result(), shape, 500, Plane(1, 0.25)).result()

    # Only a mirror across the first axis is made from one side.
    assert not sides_alike(along_y)
    along_x = shape_run.twin(shape.file.result(), shape, 500, Plane(0, 0.25)).result()
    assert sides_alike(along_x)
    with numpy.load(along_x) as found:
        assert float(found["place"]) == 0.25
        assert not found["apart"].any()


def test_shape_run_of_a_mesh_without_a_surface_says_why(shape_run):
    shape_run.begin(numpy.zeros((3, 3)), numpy.array([(0, 1, 2)]), (), 500)

    with pytest.raises(ProgramError, match="no surface"):
        shape_run.clean(500)
