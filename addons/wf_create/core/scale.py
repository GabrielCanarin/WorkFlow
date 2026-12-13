# Real-world size of an imported mesh: the stage 1 reference height, the share of the image
# the subject fills and the scale that brings the mesh to that height.
FLAT_MESH_HEIGHT = 1e-9


def reference_height(display_size: float, aspect: float, scale_z: float) -> float:
    if display_size <= 0 or aspect <= 0 or scale_z <= 0:
        raise ValueError(
            "Reference display size, aspect and scale must be positive, "
            f"got {display_size}, {aspect} and {scale_z}."
        )
    # Stage 1 widens the display size by the aspect of landscape images.
    return display_size / max(1.0, aspect) * scale_z


def subject_fraction(top_row: int, bottom_row: int, image_height: int) -> float:
    if top_row < 0 or bottom_row < top_row:
        raise ValueError(f"The subject mask is empty, got rows {top_row} to {bottom_row}.")
    if bottom_row >= image_height:
        raise ValueError(
            f"Subject rows must lie inside the image height {image_height}, got row {bottom_row}."
        )
    return (bottom_row - top_row + 1) / image_height


def subject_height(reference: float | None, fraction: float, typed_height: float) -> float:
    if reference is None:
        if typed_height <= 0:
            raise ValueError(f"Typed height must be positive, got {typed_height}.")
        return typed_height
    if reference <= 0:
        raise ValueError(f"Reference height must be positive, got {reference}.")
    if not 0 < fraction <= 1:
        raise ValueError(f"Subject fraction must be in (0, 1], got {fraction}.")
    return reference * fraction


def mesh_scale(mesh_height: float, target: float) -> float:
    if target <= 0:
        raise ValueError(f"Target height must be positive, got {target}.")
    if mesh_height < FLAT_MESH_HEIGHT:
        raise ValueError(f"The mesh is flat, its height is {mesh_height}.")
    return target / mesh_height
