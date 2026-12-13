from wf_create.core.install_plan import EngineStatus
from wf_create.ui.panel import install_button_text


def test_install_button_offers_install_when_nothing_is_installed():
    assert install_button_text(EngineStatus.NOT_INSTALLED) == "Install Engine"


def test_install_button_offers_resume_after_a_partial_install():
    assert install_button_text(EngineStatus.PARTIAL) == "Resume Install"


def test_install_button_is_hidden_once_the_install_is_complete():
    assert install_button_text(EngineStatus.INSTALLED) is None
