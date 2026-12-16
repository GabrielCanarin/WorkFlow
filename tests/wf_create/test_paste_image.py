import re
from pathlib import Path

import bpy
import pytest

import wf_create
from wf_create.canvas.tree import TREE_ID, ensure_canvas
from wf_create.operators import paste_image
from wf_create.services.pasted_image import save_pasted_image

pytestmark = pytest.mark.blender

WARNING = "Copy an image first, then press Ctrl+V on the canvas."


@pytest.fixture
def canvas(registered):
    bpy.ops.wm.read_homefile(use_empty=True)
    return ensure_canvas(bpy.data)


@pytest.fixture
def canvas_area(canvas):
    area = bpy.context.window_manager.windows[0].screen.areas[0]
    area.ui_type = TREE_ID
    area.spaces.active.node_tree = canvas
    return area


def image_cards(tree: bpy.types.NodeTree) -> list[bpy.types.Node]:
    return [node for node in tree.nodes if node.bl_idname == "WF_CreateNodeImage"]


def window_region(area: bpy.types.Area) -> bpy.types.Region:
    return next(region for region in area.regions if region.type == "WINDOW")


def paste(area: bpy.types.Area) -> set[str]:
    with bpy.context.temp_override(area=area, region=window_region(area)):
        return bpy.ops.wf_create.paste_image()


def poll(area: bpy.types.Area) -> bool:
    with bpy.context.temp_override(area=area, region=window_region(area)):
        return bpy.ops.wf_create.paste_image.poll()


def make_clipboard_image(name: str = "Pasted") -> bpy.types.Image:
    image = bpy.data.images.new(name, 8, 6, alpha=True)
    image.pixels[:] = [0.25] * (8 * 6 * 4)
    return image


@pytest.fixture
def clipboard(monkeypatch):
    seen: list[str] = []

    def fake_paste(context: bpy.types.Context, area: bpy.types.Area) -> None:
        seen.append(context.area.type)
        make_clipboard_image()

    monkeypatch.setattr(paste_image, "_clipboard_paste", fake_paste)
    return seen


def test_save_pasted_image_writes_a_png_and_removes_the_datablock(registered, tmp_path):
    image = make_clipboard_image()
    target = tmp_path / "Pasted" / "abc.png"

    path = save_pasted_image(image, target)

    assert path == target
    assert target.read_bytes().startswith(b"\x89PNG")
    assert "Pasted" not in bpy.data.images


def test_paste_image_sets_the_first_image_card_to_the_saved_file(canvas, canvas_area, clipboard):
    images_before = {image.name for image in bpy.data.images}

    result = paste(canvas_area)

    assert result == {"FINISHED"}
    [card] = image_cards(canvas)
    pasted = Path(card.image_path)
    assert pasted.parent == wf_create.state.engine_root().parent / "Pasted"
    assert pasted.suffix == ".png"
    assert re.fullmatch(r"pasted_[0-9a-f]{8}", pasted.stem)
    assert pasted.read_bytes().startswith(b"\x89PNG")
    assert {image.name for image in bpy.data.images} == images_before


def test_paste_image_runs_the_paste_in_an_image_editor_and_restores_the_canvas(
    canvas, canvas_area, clipboard
):
    paste(canvas_area)

    assert clipboard == ["IMAGE_EDITOR"]
    assert canvas_area.ui_type == TREE_ID
    assert canvas_area.spaces.active.node_tree == canvas


def test_paste_image_prefers_the_active_image_card(canvas, canvas_area, clipboard):
    first = image_cards(canvas)[0]
    second = canvas.nodes.new("WF_CreateNodeImage")
    canvas.nodes.active = second

    paste(canvas_area)

    assert first.image_path == ""
    assert second.image_path.endswith(".png")


def test_paste_image_from_a_card_button_fills_that_card(canvas, canvas_area, clipboard):
    first = image_cards(canvas)[0]
    second = canvas.nodes.new("WF_CreateNodeImage")
    canvas.nodes.active = first

    with bpy.context.temp_override(area=canvas_area, region=window_region(canvas_area)):
        bpy.ops.wf_create.paste_image(tree_name=canvas.name, node_name=second.name)

    assert first.image_path == ""
    assert second.image_path.endswith(".png")


def test_paste_image_without_an_image_on_the_clipboard_warns_and_changes_nothing(
    canvas, canvas_area, monkeypatch, capfd
):
    def empty_clipboard(context: bpy.types.Context, area: bpy.types.Area) -> None:
        raise RuntimeError("No compatible images are on the clipboard")

    monkeypatch.setattr(paste_image, "_clipboard_paste", empty_clipboard)
    images_before = {image.name for image in bpy.data.images}

    result = paste(canvas_area)

    assert result == {"CANCELLED"}
    assert f"Warning: {WARNING}" in capfd.readouterr().out
    assert [card.image_path for card in image_cards(canvas)] == [""]
    assert {image.name for image in bpy.data.images} == images_before
    assert canvas_area.ui_type == TREE_ID
    assert canvas_area.spaces.active.node_tree == canvas


def test_paste_image_when_the_paste_adds_no_image_warns(canvas, canvas_area, monkeypatch, capfd):
    monkeypatch.setattr(paste_image, "_clipboard_paste", lambda context, area: None)

    result = paste(canvas_area)

    assert result == {"CANCELLED"}
    assert f"Warning: {WARNING}" in capfd.readouterr().out
    assert [card.image_path for card in image_cards(canvas)] == [""]


def test_paste_image_polls_on_the_canvas(canvas, canvas_area):
    assert poll(canvas_area)


def test_paste_image_does_not_poll_on_a_canvas_without_image_card(canvas, canvas_area):
    for card in image_cards(canvas):
        canvas.nodes.remove(card)

    assert not poll(canvas_area)


@pytest.mark.parametrize("tree_type", ["ShaderNodeTree", "GeometryNodeTree"])
def test_paste_image_leaves_other_node_trees_to_blenders_own_paste(canvas, canvas_area, tree_type):
    canvas_area.ui_type = tree_type
    canvas_area.spaces.active.node_tree = bpy.data.node_groups.new("Other", tree_type)

    with bpy.context.temp_override(area=canvas_area, region=window_region(canvas_area)):
        assert not bpy.ops.wf_create.paste_image.poll()
        assert bpy.ops.node.clipboard_paste.poll()


def test_paste_image_does_not_poll_outside_a_node_editor(canvas, canvas_area):
    canvas_area.ui_type = "VIEW_3D"

    assert not poll(canvas_area)


def paste_keymap_items() -> list[bpy.types.KeyMapItem]:
    keymap = bpy.context.window_manager.keyconfigs.addon.keymaps.get("Node Editor")
    if keymap is None:
        return []
    return [item for item in keymap.keymap_items if item.idname == "wf_create.paste_image"]


def test_register_adds_ctrl_v_on_the_node_editor_and_unregister_removes_it():
    wf_create.register()
    items = paste_keymap_items()
    wf_create.unregister()

    [item] = items
    assert (item.type, item.value, item.ctrl, item.shift, item.alt) == (
        "V",
        "PRESS",
        True,
        False,
        False,
    )
    assert paste_keymap_items() == []
