from . import completion, detection, operators, preferences, properties, state, ui

_modules = (preferences, properties, operators, ui, detection)


def register() -> None:
    for module in _modules:
        module.register()
    state.open_session()
    state.resume_background()


def unregister() -> None:
    completion.unregister()
    state.close_session()
    for module in reversed(_modules):
        module.unregister()
