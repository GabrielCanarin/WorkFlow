import sys
from dataclasses import replace

import numpy
import pytest
from quad_doubles import never
from surface_shapes import cube

from wf_create.runtime.heat import HeatTask, paint
from wf_create.runtime.quad_engine import QuadEngineCancelled


def task(tmp_path) -> HeatTask:
    box = cube(30)
    places = numpy.array([(0.5, 0.0, 0.0), (0.5, 0.5, 0.0)])
    facing = numpy.array([(1.0, 0.0, 0.0)] * 2)
    work = tmp_path / "ação"
    return HeatTask(box.points / 2, box.triangles, places, facing, (sys.executable,), work)


def test_paint_reads_the_map_at_the_places_on_screen(tmp_path):
    job = task(tmp_path)

    painting = paint(job, never)

    assert painting.shown.shape == (2, painting.heat.levels.shape[1])
    assert painting.shown[0, 0] < 0.1
    assert painting.shown[1, 0] > 0.8
    assert not job.work.exists()


def test_paint_with_a_known_map_only_reads_it(tmp_path):
    first = paint(task(tmp_path), never)
    known = replace(first.heat, levels=numpy.full_like(first.heat.levels, 0.25))

    painting = paint(replace(task(tmp_path), known=known), never)

    assert painting.shown == pytest.approx(0.25)


def test_paint_cancelled_leaves_no_files(tmp_path):
    job = task(tmp_path)

    with pytest.raises(QuadEngineCancelled):
        paint(job, lambda: True)

    assert not job.work.exists()
