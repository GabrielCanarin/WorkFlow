# The scale that brings an imported mesh to the height typed on the 3D card.
FLAT_MESH_HEIGHT = 1e-9


def mesh_scale(mesh_height: float, target: float) -> float:
    if target <= 0:
        raise ValueError(f"Target height must be positive, got {target}.")
    if mesh_height < FLAT_MESH_HEIGHT:
        raise ValueError(f"The mesh is flat, its height is {mesh_height}.")
    return target / mesh_height
