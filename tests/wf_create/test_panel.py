from wf_create.core.install_plan import EngineStatus
from wf_create.core.requirements import Finding, Level
from wf_create.ui.panel import install_button_text, install_enabled, level_icon, needs_acceptance


def test_install_button_offers_install_when_nothing_is_installed():
    assert install_button_text(EngineStatus.NOT_INSTALLED) == "Install Engine"


def test_install_button_offers_resume_after_a_partial_install():
    assert install_button_text(EngineStatus.PARTIAL) == "Resume Install"


def test_install_button_announces_an_engine_update_before_resuming():
    text = install_button_text(EngineStatus.PARTIAL, update=True)

    assert text == "Engine update available \N{EM DASH} Resume Install"


def test_install_button_is_hidden_once_the_install_is_complete():
    assert install_button_text(EngineStatus.INSTALLED) is None


def test_install_button_offers_an_update_of_a_working_engine():
    assert install_button_text(EngineStatus.INSTALLED, update=True) == "Update Engine"


def test_install_is_enabled_only_when_the_requirements_allow_it():
    ready = [Finding("RAM", "32 GB", "16 GB", "32 GB", Level.OK)]
    low = [Finding("RAM", "8 GB", "16 GB", "32 GB", Level.BELOW_MINIMUM)]

    assert install_enabled(ready, False)
    assert not install_enabled(low, False)
    assert install_enabled(low, True)
    assert not install_enabled([], False)


def test_the_acceptance_box_shows_only_when_something_is_below_minimum():
    ready = [Finding("RAM", "32 GB", "16 GB", "32 GB", Level.OK)]
    low = [Finding("RAM", "8 GB", "16 GB", "32 GB", Level.BELOW_MINIMUM)]

    assert not needs_acceptance(ready)
    assert needs_acceptance(low)


def test_level_icons_differ_for_each_level():
    icons = {level_icon(level) for level in Level}

    assert len(icons) == 3
