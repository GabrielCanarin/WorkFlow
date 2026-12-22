# Keeps the project lean and the engine's leftovers short lived: on save the images the project
# needs are copied beside the .blend and textures of deleted meshes go to the temporary folder; on
# load, variations whose files are gone leave their cards and the engine files the project uses
# start their week again; at start, week old leftovers are deleted.
import contextlib
from pathlib import Path

import bpy

from . import state
from .canvas.tree import canvases
from .core.engine_location import pasted_folder, temporary_folder
from .core.keep import held_entries
from .runtime.cleanup import delete_expired, keep_fresh, move_to_temporary
from .runtime.comfy import MODEL_SUBFOLDER, UPLOAD_SUBFOLDER
from .services.keep_files import (
    Change,
    held_paths,
    keep_references,
    leftover_textures,
    prune_missing,
    undo_changes,
)

# Let Blender finish opening before touching the disk.
_CLEANUP_DELAY_SECONDS = 10.0
# The paths a save rewrote, by canvas, given back when it wrote a copy or failed; it lives only
# between the two handlers of one save and holds names, never datablocks.
_rewritten: dict[str, list[Change]] = {}


def temporary_roots() -> list[Path]:
    root, sent = state.engine_root(), state.engine_paths().input
    return [
        state.runs_folder(),
        sent / UPLOAD_SUBFOLDER,
        sent / MODEL_SUBFOLDER,
        pasted_folder(root),
        temporary_folder(root),
    ]


def _saved_path(args: tuple) -> Path | None:
    # Blender passes the path being written; an unsaved file has none yet.
    path = next((arg for arg in args if isinstance(arg, str) and arg), bpy.data.filepath)
    return Path(path) if path else None


@bpy.app.handlers.persistent
def before_save(*args: object) -> None:
    _rewritten.clear()
    blend = _saved_path(args)
    if blend is None:
        return
    for tree in canvases(bpy.data):
        _rewritten[tree.name] = keep_references(tree, blend, temporary_roots())


def _give_back() -> None:
    for name, changes in _rewritten.items():
        tree = bpy.data.node_groups.get(name)
        if tree is not None:
            undo_changes(tree, changes)
    _rewritten.clear()


@bpy.app.handlers.persistent
def after_save(*args: object) -> None:
    blend = _saved_path(args)
    if blend is None:
        return
    # A copy took the kept images along; the open project keeps pointing where it did.
    if Path(bpy.data.filepath) != blend:
        _give_back()
    else:
        _rewritten.clear()
    temporary = temporary_folder(state.engine_root())
    for folder in leftover_textures(blend):
        # A folder still open elsewhere is left for the next save.
        with contextlib.suppress(OSError):
            move_to_temporary(folder, temporary)


@bpy.app.handlers.persistent
def after_failed_save(*_args: object) -> None:
    _give_back()


@bpy.app.handlers.persistent
def after_load(*_args: object) -> None:
    held = []
    for tree in canvases(bpy.data):
        prune_missing(tree)
        held += held_paths(tree)
    keep_fresh(held_entries(held, temporary_roots()))


def clean_up() -> None:
    delete_expired(temporary_roots())


_HANDLERS = (
    (bpy.app.handlers.save_pre, before_save),
    (bpy.app.handlers.save_post, after_save),
    (bpy.app.handlers.save_post_fail, after_failed_save),
    (bpy.app.handlers.load_post, after_load),
)


def register() -> None:
    for handlers, handler in _HANDLERS:
        if handler not in handlers:
            handlers.append(handler)
    if not bpy.app.timers.is_registered(clean_up):
        bpy.app.timers.register(clean_up, first_interval=_CLEANUP_DELAY_SECONDS)


def unregister() -> None:
    for handlers, handler in _HANDLERS:
        if handler in handlers:
            handlers.remove(handler)
    if bpy.app.timers.is_registered(clean_up):
        bpy.app.timers.unregister(clean_up)
