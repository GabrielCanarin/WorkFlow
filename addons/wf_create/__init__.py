from . import canvas, completion, detection, operators, preferences, properties, redraw, state, ui

_modules = (preferences, properties, canvas, operators, ui, detection, redraw)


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
