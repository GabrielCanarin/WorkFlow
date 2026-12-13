import bpy
import pytest

from wf_create.canvas.tree import CANVAS_NAME, TREE_ID
from wf_create.operators.open_canvas import WORKSPACE_NAME

pytestmark = pytest.mark.blender


@pytest.fixture
def canvas_file(registered):
    bpy.ops.wm.read_homefile(use_empty=True)
    return bpy.data


def canvas_trees() -> list[bpy.types.NodeTree]:
    return [group for group in bpy.data.node_groups if group.bl_idname == TREE_ID]


def create_workspaces() -> list[bpy.types.WorkSpace]:
    return [workspace for workspace in bpy.data.workspaces if workspace.name == WORKSPACE_NAME]


def test_open_canvas_creates_the_canvas_tree(canvas_file):
    result = bpy.ops.wf_create.open_canvas()

    assert result == {"FINISHED"}
    assert [tree.name for tree in canvas_trees()] == [CANVAS_NAME]
    assert len(canvas_trees()[0].nodes) == 2


def test_open_canvas_creates_the_workspace_with_the_canvas_beside_a_viewport(canvas_file):
    bpy.ops.wf_create.open_canvas()

    workspace = bpy.data.workspaces[WORKSPACE_NAME]
    areas = workspace.screens[0].areas
    editors = [area for area in areas if area.ui_type == TREE_ID]
    assert len(editors) == 1
    assert editors[0].spaces.active.node_tree == canvas_trees()[0]
    assert any(area.type == "VIEW_3D" for area in areas)


def test_open_canvas_reuses_the_workspace(canvas_file):
    bpy.ops.wf_create.open_canvas()
    workspaces = len(bpy.data.workspaces)

    result = bpy.ops.wf_create.open_canvas()

    assert result == {"FINISHED"}
    assert len(bpy.data.workspaces) == workspaces
    assert len(create_workspaces()) == 1
    assert len(canvas_trees()) == 1


def test_open_canvas_without_a_window_still_creates_the_canvas(canvas_file):
    with bpy.context.temp_override(window=None):
        result = bpy.ops.wf_create.open_canvas()

    assert result == {"FINISHED"}
    assert len(canvas_trees()) == 1
    assert not create_workspaces()


def test_open_canvas_hides_the_canvas_sidebar(canvas_file):
    bpy.ops.wf_create.open_canvas()

    areas = bpy.data.workspaces[WORKSPACE_NAME].screens[0].areas
    editor = next(area for area in areas if area.ui_type == TREE_ID)
    assert editor.spaces.active.show_region_ui is False


def test_frame_canvas_without_a_window_does_nothing(canvas_file):
    from wf_create.operators.open_canvas import frame_canvas

    assert frame_canvas() is None
