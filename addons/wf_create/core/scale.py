# Real-world size of an imported mesh: the stage 1 reference height, the share of the image
# the subject fills and the scale that brings the mesh to that height.
FLAT_MESH_HEIGHT = 1e-9


def reference_height(display_size: float, aspect: float, height_axis: float) -> float:
    # height_axis is the world length of the empty's local Y axis, where the image height lies.
    if display_size <= 0 or aspect <= 0 or height_axis <= 0:
        raise ValueError(
            "Reference display size, aspect and height axis must be positive, "
            f"got {display_size}, {aspect} and {height_axis}."
        )
    # Stage 1 widens the display size by the aspect of landscape images.
    return display_size / max(1.0, aspect) * height_axis


def subject_fraction(subject_rows: int, image_height: int) -> float:
    if subject_rows <= 0:
        raise ValueError(f"The subject mask is empty, got {subject_rows} rows.")
    if subject_rows > image_height:
        raise ValueError(
            f"Subject rows must fit inside the image height {image_height}, got {subject_rows}."
        )
    return subject_rows / image_height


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
