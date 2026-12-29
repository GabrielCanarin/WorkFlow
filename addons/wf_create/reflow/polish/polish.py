# The last touch: fewer irregular vertices, and the finish round what was laid again. It stands only
# when the mark does not fall.
from ..limbs.ease import eased
from ..quad_mesh import QuadMesh
from ..rows.close import borders_of
from ..rows.straighten import least_wrong
from ..shape import Shape
from .marks import Judge
from .search import with_fewer_irregular


def polished(shape: Shape, mesh: QuadMesh) -> QuadMesh:
    laid = with_fewer_irregular(shape, mesh)
    if laid is mesh:
        return mesh
    after = least_wrong([eased(shape, mesh, laid), mesh], borders_of(shape))
    judge = Judge(shape)
    # To one decimal: less than that is no difference.
    return after if round(judge.mark(after), 1) >= round(judge.mark(mesh), 1) else mesh
