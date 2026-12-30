# The surface round a form laid out flat, and the way back from the flat onto the surface.
import numpy

from ...services.polylines import point_tree
from ...services.surface_topology import Walls
from ..guides.form import Form, frame, laid
from ..guides.rays import STEP, rays_from
from ..native import NearestPlaces
from ..vectors import unit

# In quads: a place farther than this from the rays is not on the chart.
_BESIDE = 0.9


class RayChart:
    # Rays over the surface from the middle of a form: true along each ray, whatever overhangs.
    def __init__(self, ground: NearestPlaces, form: Form, quad: float, reach: float) -> None:
        # reach: in quads.
        rays = rays_from(ground, form.middle, form.facing, quad, reach)
        self._quad, self._places, self._normals = quad, rays.places, rays.normals
        self._rays, self._steps = self._places.shape[:2]
        self._tree = point_tree(self._places.reshape(-1, 3))
        self._turns = numpy.arange(self._rays) * 2 * numpy.pi / self._rays
        lengths = numpy.linalg.norm(numpy.diff(self._places, axis=1), axis=2)
        self._along = numpy.array(
            [[ray[:step].sum() for step in range(self._steps)] for ray in lengths]
        )

    def flat(self, places: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
        # Where each place lies on the chart, and whether it does at all.
        found = [self._tree.find(place)[1:] for place in places.tolist()]
        nearest, away = numpy.array(found).reshape(-1, 2).T
        ray, step = numpy.divmod(nearest.astype(int), self._steps)
        before, after = numpy.maximum(step - 1, 0), numpy.minimum(step + 1, self._steps - 1)
        ahead = unit(self._places[ray, after] - self._places[ray, before])
        aside = numpy.cross(self._normals[ray, step], ahead)
        off = places - self._places[ray, step]
        cosine, sine = numpy.cos(self._turns[ray]), numpy.sin(self._turns[ray])
        out = self._along[ray, step] + numpy.vecdot(off, ahead)
        beside = numpy.vecdot(off, aside)
        flat = numpy.stack((cosine * out - sine * beside, sine * out + cosine * beside), axis=1)
        return flat, (away < _BESIDE * self._quad) & (step < self._steps - 1)

    def at(self, flat: numpy.ndarray) -> numpy.ndarray:
        # Between the two rays and the two steps beside each place.
        steps = numpy.linalg.norm(flat, axis=1) / (self._quad * STEP)
        turns = (numpy.arctan2(flat[:, 1], flat[:, 0]) % (2 * numpy.pi)) / (2 * numpy.pi)
        turns = turns * self._rays
        steps = numpy.minimum(steps, self._steps - 1.001)
        ray, step = numpy.floor(turns).astype(int) % self._rays, numpy.floor(steps).astype(int)
        after = (ray + 1) % self._rays
        on, out = (turns - numpy.floor(turns))[:, None], (steps - step)[:, None]
        places = self._places
        first = places[ray, step] * (1 - out) + places[ray, step + 1] * out
        second = places[after, step] * (1 - out) + places[after, step + 1] * out
        return first * (1 - on) + second * on


class SideView:
    # A form seen straight from outside: rays would lose their way in the slits of a busy place.
    def __init__(self, walls: Walls, form: Form, quad: float) -> None:
        self._walls, self._form, self._quad = walls, form, quad
        self._first, self._second = frame(form.facing)

    def flat(self, places: numpy.ndarray) -> numpy.ndarray:
        off = places - self._form.middle
        return numpy.stack((off @ self._first, off @ self._second), axis=1)

    def at(self, flat: numpy.ndarray) -> numpy.ndarray:
        return laid(self._walls, self._form.middle, self._form.facing, flat, self._quad)
