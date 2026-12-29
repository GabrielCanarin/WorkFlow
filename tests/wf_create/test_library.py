import ctypes

import pytest
from quad_doubles import needs_engine

from wf_create.services import library
from wf_create.services.library import opened


@pytest.mark.parametrize("name", ["geometry", "voxels"])
def test_opened_where_there_is_no_library_gives_nothing(tmp_path, monkeypatch, name):
    monkeypatch.setattr(library, "_BIN", tmp_path)

    assert opened(name, {}) is None


@needs_engine
def test_opened_tells_what_the_functions_give_back():
    found = opened("geometry", {"points_new": ctypes.c_void_p, "points_free": None})

    assert found.points_new.restype is ctypes.c_void_p
    assert found.points_free.restype is None


@needs_engine
def test_opened_leaves_an_older_library_without_a_function_alone():
    assert opened("geometry", {"points_new": ctypes.c_void_p, "made_later": None}) is None
