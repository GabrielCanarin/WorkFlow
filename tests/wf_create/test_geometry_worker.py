import json

import numpy
import pytest

from wf_create import geometry_worker


@pytest.mark.parametrize(
    ("error", "told"),
    [
        (ValueError("The mesh has no surface."), "The mesh has no surface."),
        (
            numpy.linalg.LinAlgError("Singular matrix"),
            "The step heat broke: LinAlgError: Singular matrix",
        ),
    ],
    ids=["the mesh", "the step"],
)
def test_serve_tells_what_is_wrong_with_the_mesh_from_a_step_that_breaks(
    tmp_path, monkeypatch, error, told
):
    def heat(*_):
        raise error

    monkeypatch.setattr(geometry_worker, "_steps", lambda: {"heat": heat})
    answer = tmp_path / "answer"

    geometry_worker.serve([json.dumps({"answer": str(answer), "arguments": ["heat", "0"]})])

    assert answer.read_text() == told
