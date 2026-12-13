import pytest

from wf_create.core.downloads import Action, plan_download, safe_member


def test_plan_download_skips_a_complete_file():
    result = plan_download(final_size=100, partial_size=None, expected=100)

    assert result == (Action.SKIP, 0)


def test_plan_download_resumes_a_partial_file():
    result = plan_download(final_size=None, partial_size=40, expected=100)

    assert result == (Action.RESUME, 40)


def test_plan_download_restarts_when_partial_is_larger_than_expected():
    result = plan_download(final_size=None, partial_size=150, expected=100)

    assert result == (Action.RESTART, 0)


def test_plan_download_restarts_when_nothing_exists():
    result = plan_download(final_size=None, partial_size=None, expected=100)

    assert result == (Action.RESTART, 0)


def test_plan_download_restarts_when_final_has_the_wrong_size():
    result = plan_download(final_size=90, partial_size=None, expected=100)

    assert result == (Action.RESTART, 0)


def test_plan_download_unknown_size_skips_an_existing_final_file():
    result = plan_download(final_size=500, partial_size=None, expected=0)

    assert result == (Action.SKIP, 0)


def test_plan_download_unknown_size_restarts_a_partial_file():
    result = plan_download(final_size=None, partial_size=500, expected=0)

    assert result == (Action.RESTART, 0)


def test_safe_member_strips_the_top_folder():
    result = safe_member("ComfyUI-abc/nodes/main.py")

    assert result is not None
    assert result.as_posix() == "nodes/main.py"


def test_safe_member_top_folder_alone_has_no_parts():
    result = safe_member("ComfyUI-abc/")

    assert result is not None
    assert result.parts == ()


@pytest.mark.parametrize("name", ["a/../../x", "/etc/x", "a/C:/x", "a/..", "a\\..\\x"])
def test_safe_member_rejects_escaping_paths(name):
    assert safe_member(name) is None
