import pytest

from wf_create.core.flow import Stage, next_stage, read_stage, stages_after


@pytest.mark.parametrize(
    ("last", "expected"),
    [
        (None, Stage.PARTS),
        (Stage.PARTS, Stage.VIEWS),
        (Stage.VIEWS, Stage.MESH),
        (Stage.MESH, Stage.TEXTURE),
        (Stage.TEXTURE, Stage.PARTS),
    ],
)
def test_next_stage_follows_the_flow_and_starts_over_after_texture(last, expected):
    assert next_stage(last) is expected


def test_stages_after_tries_every_stage_once_from_the_next():
    assert stages_after(Stage.VIEWS) == (Stage.MESH, Stage.TEXTURE, Stage.PARTS, Stage.VIEWS)
    assert stages_after(None) == (Stage.PARTS, Stage.VIEWS, Stage.MESH, Stage.TEXTURE)


@pytest.mark.parametrize(("value", "expected"), [(2, Stage.MESH), ("1", Stage.VIEWS)])
def test_read_stage_reads_a_stored_stage(value, expected):
    assert read_stage(value) is expected


@pytest.mark.parametrize("value", [None, 9, "x"])
def test_read_stage_is_none_for_anything_else(value):
    assert read_stage(value) is None
