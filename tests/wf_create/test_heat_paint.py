import bpy
import numpy
import pytest

from wf_create.core.mirror import Plane
from wf_create.services.heat_paint import (
    Canvas,
    Dab,
    Ground,
    erase_paint,
    painted_heat,
    read_paint,
    reflections,
    sampled_paint,
    surroundings,
    unpainted,
    write_paint,
)

pytestmark = pytest.mark.blender

UP = numpy.array((0.0, 0.0, 1.0))


def sheet(side: int = 41) -> Canvas:
    line = numpy.linspace(-1, 1, side)
    x, y = numpy.meshgrid(line, line, indexing="ij")
    places = numpy.stack((x, y, numpy.zeros_like(x)), axis=2).reshape(-1, 3)
    return Canvas(Ground(places, numpy.tile(UP, (len(places), 1))), unpainted(len(places)))


def dab(heat: float = 1.0, centre: tuple = (0, 0, 0), share: float = 1.0, facing=UP) -> Dab:
    return Dab(numpy.array(centre, float), facing, 0.3, share, heat)


def at(canvas: Canvas, x: float, y: float) -> int:
    return int(numpy.linalg.norm(canvas.ground.places[:, :2] - (x, y), axis=1).argmin())


def test_dab_brings_the_middle_to_its_heat_and_leaves_what_is_beyond_its_radius():
    canvas = sheet()
    automatic = numpy.full(len(canvas.ground.places), 0.4)

    canvas.apply(dab(heat=1.0))

    heat = painted_heat(automatic, canvas.paint)
    assert heat[at(canvas, 0, 0)] == pytest.approx(1)
    assert 0.4 < heat[at(canvas, 0.15, 0)] < 1
    assert heat[at(canvas, 0.35, 0)] == pytest.approx(0.4)


def test_dabs_one_over_the_other_never_leave_the_scale():
    canvas = sheet()

    for heat in (1.0, 1.0, 0.0, 1.0):
        canvas.apply(dab(heat, share=0.6))

    for automatic in (0.0, 1.0):
        heat = painted_heat(numpy.full(len(canvas.ground.places), automatic), canvas.paint)
        assert heat.min() >= 0
        assert heat.max() <= 1 + 1e-6


def test_dab_does_not_go_through_to_the_other_wall():
    canvas = sheet()

    canvas.apply(dab(facing=-UP))

    assert not canvas.paint.any()


def test_surroundings_take_away_a_hot_spot():
    canvas = sheet()
    distance = numpy.linalg.norm(canvas.ground.places, axis=1)
    automatic = numpy.where(distance < 0.2, 1.0, 0.2)

    around = surroundings(canvas.ground, dab(), lambda chosen: automatic[chosen])
    canvas.apply(around)

    assert painted_heat(automatic, canvas.paint)[at(canvas, 0, 0)] == pytest.approx(0.2)


def test_surroundings_of_a_slope_keep_the_slope():
    canvas = sheet()
    automatic = canvas.ground.places[:, 0] / 2 + 0.5

    canvas.apply(surroundings(canvas.ground, dab(), lambda chosen: automatic[chosen]))

    heat = painted_heat(automatic, canvas.paint)
    assert heat[at(canvas, -0.15, 0)] < heat[at(canvas, 0, 0)] < heat[at(canvas, 0.15, 0)]
    assert heat[at(canvas, 0, 0)] == pytest.approx(0.5, abs=0.02)


def test_surroundings_with_nothing_around_give_no_dab():
    canvas = sheet()
    wide = Dab(numpy.zeros(3), UP, 5.0, 1.0)

    assert surroundings(canvas.ground, wide, lambda chosen: numpy.zeros(len(chosen))) is None


def test_reflections_cover_every_mirrored_side():
    first = dab(centre=(0.5, 0.4, 0))

    dabs = reflections(first, (Plane(0, 0.0), Plane(1, 0.1)))

    centres = {tuple(numpy.round(other.centre, 6).tolist()) for other in dabs}
    assert centres == {(0.5, 0.4, 0), (-0.5, 0.4, 0), (0.5, -0.2, 0), (-0.5, -0.2, 0)}


def test_sampled_paint_takes_the_wall_that_faces_the_same_way():
    front = sheet()
    front.apply(dab())
    places, facing = front.ground.places, front.ground.facing

    sampled = sampled_paint(
        numpy.concatenate((places, places - (0, 0, 0.001))),
        numpy.concatenate((facing, -facing)),
        numpy.concatenate((front.paint, unpainted(len(places)))),
        numpy.array([(0, 0, 0), (0, 0, 0), (0.9, 0.9, 0)], float),
        numpy.array([UP, -UP, UP]),
    )

    assert sampled[:, 0] == pytest.approx([1, 0, 0])


def test_paint_is_kept_on_the_mesh_until_it_is_erased(clean_scene):
    mesh = bpy.data.meshes.new("Flag")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    assert read_paint(mesh) is None
    paint = numpy.array([(0, 0), (0.5, 0.25), (1, 1)], numpy.float32)

    write_paint(mesh, paint)

    assert read_paint(mesh) == pytest.approx(paint)
    erase_paint(mesh)
    assert read_paint(mesh) is None
