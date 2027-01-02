from pathlib import Path

import numpy
import pytest
from reflow_tubes import ROWS, open_tube
from surface_shapes import cube

from wf_create.reflow.cuts.unlike import borders_alike
from wf_create.services.surface_topology import halves

pytestmark = pytest.mark.blender

COUNT = 400


@pytest.fixture
def twin(tmp_path) -> Path:
    # What is known of a shape that is alike on both sides of x = 0.
    file = tmp_path / "twin.npz"
    numpy.savez(file, turn=0.0, place=0.0)
    return file


def lying(low: float, high: float) -> tuple[numpy.ndarray, numpy.ndarray]:
    tube = open_tube()
    along = low + (high - low) * tube.points[:, 2] / ROWS
    return numpy.column_stack((along, tube.points[:, :2])), halves(tube.quads)


def test_borders_alike_where_both_ends_are_as_far_from_the_mirror(twin):
    assert borders_alike(lying(-12, 12), twin, COUNT)


def test_borders_not_alike_where_one_side_was_cut_off(twin):
    assert not borders_alike(lying(-6, 12), twin, COUNT)


def test_borders_alike_of_a_closed_shape(twin):
    block = cube(6)

    assert borders_alike((block.points, block.triangles), twin, COUNT)
