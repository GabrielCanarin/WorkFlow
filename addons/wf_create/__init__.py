from . import (
    canvas,
    completion,
    detection,
    heat_reader,
    housekeeping,
    keymaps,
    operators,
    parts_on_screen,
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
    heat_reader.unregister()
    parts_on_screen.unregister()
    completion.unregister()
    state.close_session()
    for module in reversed(_modules):
        module.unregister()
