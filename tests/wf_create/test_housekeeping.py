import os
import time

import bpy
import pytest
from blend_builders import save_image

import wf_create
from wf_create import housekeeping, state
from wf_create.canvas.tree import ensure_canvas
from wf_create.core.keep import DAY_SECONDS
from wf_create.services.part_cards import set_images

pytestmark = pytest.mark.blender


def test_the_handlers_live_between_register_and_unregister():
    wf_create.register()
    hooked = [housekeeping.before_save in bpy.app.handlers.save_pre]
    hooked.append(housekeeping.after_save in bpy.app.handlers.save_post)
    hooked.append(housekeeping.after_load in bpy.app.handlers.load_post)
    timer = bpy.app.timers.is_registered(housekeeping.clean_up)
    wf_create.unregister()

    assert hooked == [True, True, True]
    assert timer
    assert housekeeping.before_save not in bpy.app.handlers.save_pre
    assert not bpy.app.timers.is_registered(housekeeping.clean_up)


def test_saving_keeps_the_chosen_part_image_beside_the_blend(registered, tmp_path):
    bpy.ops.wm.read_homefile(use_empty=True)
    tree = ensure_canvas(bpy.data)
    output = state.engine_paths().output / "wf_create" / "run"
    part = tree.nodes.new("WF_CreateNodePart")
    part.part = "Hat"
    set_images(part, [save_image(output / "hat.png", 4, 4)])
    blend = tmp_path / "project" / "witch.blend"
    blend.parent.mkdir()

    bpy.ops.wm.save_as_mainfile(filepath=str(blend))

    assert part.images[0].path == "//references/Hat.png"
    assert (blend.parent / "references" / "Hat.png").is_file()


def test_old_engine_runs_are_deleted(registered):
    run = state.engine_paths().output / "wf_create" / "old"
    run.mkdir(parents=True)
    stamp = time.time() - 8 * DAY_SECONDS
    os.utime(run, (stamp, stamp))

    housekeeping.clean_up()

    assert not run.exists()


@pytest.mark.parametrize("folder", ["wf_create", "3d"])
def test_old_copies_sent_to_the_engine_are_deleted(registered, folder):
    copy = state.engine_paths().input / folder / "sent.glb"
    copy.parent.mkdir(parents=True)
    copy.write_bytes(b"mesh")
    stamp = time.time() - 8 * DAY_SECONDS
    os.utime(copy, (stamp, stamp))

    housekeeping.clean_up()

    assert not copy.exists()


def test_saving_a_copy_leaves_the_open_project_as_it_was(registered, tmp_path):
    bpy.ops.wm.read_homefile(use_empty=True)
    tree = ensure_canvas(bpy.data)
    output = state.engine_paths().output / "wf_create" / "run"
    part = tree.nodes.new("WF_CreateNodePart")
    part.part = "Hat"
    made = save_image(output / "hat.png", 4, 4)
    set_images(part, [made])
    copy = tmp_path / "backup" / "witch.blend"
    copy.parent.mkdir()

    bpy.ops.wm.save_as_mainfile(filepath=str(copy), copy=True)

    assert part.images[0].path == str(made)
    assert (copy.parent / "references" / "Hat.png").is_file()


def test_opening_a_project_keeps_the_engine_files_it_uses_for_another_week(registered):
    bpy.ops.wm.read_homefile(use_empty=True)
    tree = ensure_canvas(bpy.data)
    used = state.engine_paths().output / "wf_create" / "used"
    unused = state.engine_paths().output / "wf_create" / "unused"
    part = tree.nodes.new("WF_CreateNodePart")
    set_images(part, [save_image(used / "hat.png", 4, 4)])
    save_image(unused / "boot.png", 4, 4)
    stamp = time.time() - 8 * DAY_SECONDS
    for run in (used, unused):
        os.utime(run, (stamp, stamp))

    housekeeping.after_load()
    housekeeping.clean_up()

    assert used.is_dir()
    assert not unused.exists()


def test_a_texture_folder_that_cannot_move_is_left_and_the_rest_move(
    registered, monkeypatch, tmp_path
):
    blend = tmp_path / "project" / "x.blend"
    folders = [blend.parent / "textures" / name for name in ("Cat", "Dog")]
    monkeypatch.setattr(housekeeping, "leftover_textures", lambda path: folders)
    moved = []

    def move(folder, temporary):
        if folder.name == "Cat":
            raise PermissionError("in use")
        moved.append(folder.name)

    monkeypatch.setattr(housekeeping, "move_to_temporary", move)

    housekeeping.after_save(str(blend))

    assert moved == ["Dog"]
