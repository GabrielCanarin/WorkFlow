# What the eye minds about the quads of a new net.
from dataclasses import dataclass

import numpy

from ..quad_mesh import QuadMesh
from ..vectors import unit


@dataclass(frozen=True)
class Shapes:
    corners: numpy.ndarray
    sides: numpy.ndarray
    # Of each side of each quad, and in degrees how far each corner is from square.
    lengths: numpy.ndarray
    slants: numpy.ndarray
    # As a cosine: how far the worst corner of each quad faces from the surface.
    upright: numpy.ndarray

    @property
    def aspects(self) -> numpy.ndarray:
        return self.lengths.max(axis=1) / (self.lengths.min(axis=1) + 1e-30)

    @property
    def areas(self) -> numpy.ndarray:
        corners = self.corners
        across = numpy.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])
        return numpy.linalg.norm(across, axis=1) / 2


def shapes_of(mesh: QuadMesh, facing: numpy.ndarray) -> Shapes:
    # facing: how the surface faces at each quad.
    corners = mesh.points[mesh.quads]
    sides = numpy.roll(corners, -1, axis=1) - corners
    lengths = numpy.linalg.norm(sides, axis=2)
    cosines = -(sides * numpy.roll(sides, 1, axis=1)).sum(axis=2)
    cosines = cosines / (lengths * numpy.roll(lengths, 1, axis=1) + 1e-30)
    slants = numpy.abs(numpy.arccos(numpy.clip(cosines, -1, 1)) - numpy.pi / 2)
    faced = unit(numpy.cross(sides, numpy.roll(sides, -1, axis=1)))
    upright = (faced * facing[:, None]).sum(axis=2).min(axis=1)
    return Shapes(corners, sides, lengths, numpy.degrees(slants), upright)


def quarter_turn(corners: numpy.ndarray) -> float:
    # The way that rows run on the plane, as an angle within a quarter turn. corners: of each quad.
    sides = numpy.concatenate((corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 1]))
    turned = (sides[:, 0] + 1j * sides[:, 1]) ** 4
    whole = turned / numpy.maximum(numpy.abs(turned), 1e-30) ** 0.75
    return float(numpy.angle(whole.sum()) / 4)


def between_quarters(turn: float) -> float:
    # How far two ways that differ by this are apart for rows, from 0 to 1.
    quarter = numpy.pi / 4
    return abs((turn + quarter) % (numpy.pi / 2) - quarter) / quarter
