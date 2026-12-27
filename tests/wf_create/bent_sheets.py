# Sheets of quads that are bent: folded square along a line, like the edge of a box, or round.
import numpy
from quad_sheets import quad_sheet, walls_of

from wf_create.services.polylines import Line


def bent(points: numpy.ndarray, fold: float) -> numpy.ndarray:
    across = points[:, 0]
    return numpy.stack(
        (numpy.minimum(across, fold), points[:, 1], points[:, 2] - numpy.maximum(across - fold, 0)),
        axis=1,
    )


def bent_sheet(size: int, fold: float):
    # Its quads, which know nothing of the fold when it is not on a row, and the real surface.
    points, quads = quad_sheet(size, size)
    wall, faces = quad_sheet(2, 1)
    wall *= (fold, size, 1)
    wall[-2:, 0] = size
    return bent(points, fold), quads, walls_of(bent(wall, fold), faces)


def fold_line(size: int, fold: float) -> Line:
    return Line(numpy.array([(fold, 0.0, 0.0), (fold, float(size), 0.0)]))


def crossed_walls():
    # The two walls of a thin arch. The quads of the inner one are half as wide, and its odd rows
    # show through the flat quads of the outer one. Also which vertices are of the inner one.
    pieces, faces = [], []
    for radius, across, inwards in ((10.0, 8, False), (9.97, 16, True)):
        points, quads = quad_sheet(across, 4)
        turn = (points[:, 0] / across - 0.5) * numpy.pi / 2
        round_ = radius * numpy.sin(turn), points[:, 1] * 2, radius * numpy.cos(turn)
        faces.append((quads[:, ::-1] if inwards else quads) + sum(map(len, pieces)))
        pieces.append(numpy.stack(round_, axis=1))
    inner = numpy.arange(sum(map(len, pieces))) >= len(pieces[0])
    return numpy.concatenate(pieces), numpy.concatenate(faces), inner
