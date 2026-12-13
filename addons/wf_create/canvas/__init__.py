import bpy

from . import cards, sockets, tree

classes = (*sockets.classes, *cards.classes, *tree.classes)
_register_classes, _unregister_classes = bpy.utils.register_classes_factory(classes)


def register() -> None:
    _register_classes()
    cards.open_previews()


def unregister() -> None:
    cards.close_previews()
    _unregister_classes()
