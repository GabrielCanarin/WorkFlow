from . import (
    canvas,
    completion,
    crease_reader,
    detection,
    heat_reader,
    housekeeping,
    keymaps,
    operators,
    preferences,
    properties,
    redraw,
    sides_check,
    state,
    ui,
)

_modules = (
    preferences,
    properties,
    canvas,
    operators,
    keymaps,
    ui,
    detection,
    redraw,
    housekeeping,
)


def register() -> None:
    for module in _modules:
        module.register()
    state.open_session()
    state.resume_background()


def unregister() -> None:
    sides_check.unregister()
    crease_reader.unregister()
    heat_reader.unregister()
    completion.unregister()
    state.close_session()
    for module in reversed(_modules):
        module.unregister()
