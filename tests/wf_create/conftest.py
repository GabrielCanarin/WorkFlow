import pytest

import wf_create


@pytest.fixture(scope="session")
def addon():
    wf_create.register()
    yield wf_create
    wf_create.unregister()
