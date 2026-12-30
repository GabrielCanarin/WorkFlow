# The slow steps of the clean surface in the library `voxels`: voxels (OpenVDB), fewer triangles
# (Blender's Decimate) and the two long sums of surface_relief.py. The numbers are the ones Blender
# and numpy give, bit for bit; where the library is missing, those do the work.
import ctypes
import os
from collections.abc import Sequence

import numpy

from .library import opened

_THREADS = min(16, os.cpu_count() or 1)

Mesh = tuple[numpy.ndarray, numpy.ndarray]
_long, _float, _double = ctypes.c_int64, ctypes.c_float, ctypes.c_double

_FUNCTIONS = {
    **dict.fromkeys(("voxels_moved", "voxels_near"), ctypes.c_void_p),
    **dict.fromkeys(("decimated", "relief_calm", "relief_laid", "relief_ready"), ctypes.c_int),
    "voxels_take": None,
}


def _ready() -> ctypes.CDLL | None:
    library = opened("voxels", _FUNCTIONS)
    # The sums are written for processors with AVX2, which has been in all of them since 2013.
    return library if library and library.relief_ready() else None


LIBRARY = _ready()


def _at(values: numpy.ndarray) -> ctypes.c_void_p:
    return values.ctypes.data_as(ctypes.c_void_p)


def _single(values: numpy.ndarray) -> numpy.ndarray:
    return numpy.ascontiguousarray(values, dtype=numpy.float32)


def _double_ones(values: numpy.ndarray) -> numpy.ndarray:
    return numpy.ascontiguousarray(values, dtype=numpy.float64)


def moved(
    points: numpy.ndarray,
    triangles: numpy.ndarray,
    voxel: float,
    band: float,
    offsets: Sequence[float],
) -> Mesh | None:
    # The quads of the surface after each move, or nothing where it cannot be done.
    def made(mesh: tuple, sizes: ctypes.Array) -> int | None:
        steps = _single(numpy.array(offsets))
        grid = _float(voxel), _float(band)
        return LIBRARY.voxels_moved(*mesh, *grid, _at(steps), _long(len(steps)), sizes)

    return _skin(points, triangles, made)


def near(  # noqa: PLR0913, PLR0917 - as in surface_voxels.py
    points: numpy.ndarray,
    triangles: numpy.ndarray,
    places: numpy.ndarray,
    reach: float,
    voxel: float,
    band: float,
) -> Mesh | None:
    def made(mesh: tuple, sizes: ctypes.Array) -> int | None:
        dots = _single(places)
        balls = _at(dots), _long(len(dots)), _float(reach)
        return LIBRARY.voxels_near(*mesh, *balls, _float(voxel), _float(band), sizes)

    return _skin(points, triangles, made)


def _skin(points: numpy.ndarray, triangles: numpy.ndarray, made) -> Mesh | None:  # noqa: ANN001
    points, triangles = _single(points), numpy.ascontiguousarray(triangles, dtype=numpy.int32)
    sizes = (_long * 2)()
    mesh = _at(points), _long(len(points)), _at(triangles), _long(len(triangles))
    skin = made(mesh, sizes)
    if not skin:
        return None
    found = numpy.empty((sizes[0], 3), dtype=numpy.float32)
    quads = numpy.empty((sizes[1], 4), dtype=numpy.int32)
    LIBRARY.voxels_take(ctypes.c_void_p(skin), _at(found), _at(quads))
    return found, quads.astype(numpy.int64)


def decimated(points: numpy.ndarray, triangles: numpy.ndarray, ratio: float) -> Mesh:
    points = numpy.array(points, dtype=numpy.float32, order="C")
    triangles = numpy.array(triangles, dtype=numpy.int32, order="C")
    left = (_long * 2)()
    mesh = _at(points), _long(len(points)), _at(triangles), _long(len(triangles))
    if not LIBRARY.decimated(*mesh, _float(ratio), left, _THREADS):
        raise MemoryError("Not enough memory to take triangles away.")
    return points[: left[0]].copy(), triangles[: left[1]].copy()


def calm_normals(  # noqa: PLR0913 - the numbers of surface_relief.py
    middles: numpy.ndarray,
    given: numpy.ndarray,
    areas: numpy.ndarray,
    *,
    width: float,
    reach: float,
    same_side: float,
    corner: float,
    rounds: int,
    most: int,
) -> numpy.ndarray | None:
    calm, count = numpy.empty((len(middles), 3)), _long(len(middles))
    done = LIBRARY.relief_calm(
        count,
        *map(_at, map(_single, (middles, given, areas))),
        _at(numpy.array((width, reach, same_side, corner))),
        rounds,
        _long(most),
        _at(calm),
        _THREADS,
    )
    return calm if done else None


def laid(  # noqa: PLR0913 - the numbers of surface_relief.py
    points: numpy.ndarray,
    triangles: numpy.ndarray,
    sides: numpy.ndarray,
    hold: float,
    *,
    steps: int,
    enough: float,
) -> numpy.ndarray:
    placed, held = numpy.array(points, dtype=numpy.float64, order="C"), hold * points
    done = LIBRARY.relief_laid(
        _long(len(points)),
        _long(len(triangles)),
        _at(numpy.ascontiguousarray(triangles, dtype=numpy.int64)),
        *map(_at, map(_double_ones, (sides, held))),
        _double(hold),
        steps,
        _double(enough),
        _at(placed),
        _THREADS,
    )
    if not done:
        raise MemoryError("Not enough memory to lay the clean surface.")
    return placed
