from concurrent.futures import Future
from pathlib import Path

import pytest

from wf_create.runtime.programs import ProgramCancelled, ProgramError
from wf_create.runtime.shape_files import waited


def test_waited_gives_the_file_once_it_is_there():
    file = Future()
    asked = []

    def cancelled() -> bool:
        asked.append(True)
        if len(asked) == 3:
            file.set_result(Path("clean.npz"))
        return False

    assert waited(file, cancelled) == Path("clean.npz")
    assert len(asked) == 3


def test_waited_cancelled_stops():
    with pytest.raises(ProgramCancelled):
        waited(Future(), lambda: True)


def test_waited_for_a_file_that_could_not_be_made_says_why():
    file = Future()
    file.set_exception(ProgramError("No surface."))

    with pytest.raises(ProgramError, match="No surface"):
        waited(file, lambda: False)
