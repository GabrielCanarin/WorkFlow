# A part that was cut out on one side only, like one arm: its sides are not each other's image, even
# where the shape is.
from pathlib import Path

import numpy

from ...core.mirror import Plane
from ...services.polylines import point_tree, reflected
from ...services.solid import Mesh
from ...services.step_files import loaded
from ...services.surface_topology import surface_edges
from ...services.symmetry import turned
from ..measure import quad_side

# In quads: how far a border may be from its image.
_AS_FAR = 0.5


def borders_alike(mesh: Mesh, twin: Path, count: int) -> bool:
    # twin: the file that says across which plane the sides of the mesh are alike.
    points, triangles = mesh
    border = numpy.unique(surface_edges(triangles).border)
    if not len(border):
        return True
    found = loaded(str(twin))
    places = turned(points[border], float(found["turn"]))
    image = reflected(places, Plane(0, float(found["place"])))
    away = point_tree(places).nearest(image)[1]
    return bool(away.max() < _AS_FAR * quad_side(points, triangles, count))
