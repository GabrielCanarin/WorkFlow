import bpy
import pytest
from quad_doubles import QUAD, RESULT, TRACED, steps

from wf_create import completion, state
from wf_create.canvas import cards
from wf_create.canvas.tree import ensure_canvas, last_stage
from wf_create.core.flow import Stage
from wf_create.services.retopology import measure_sides, read_surface

pytestmark = pytest.mark.blender

WORKS = steps(trace=TRACED, place=f"{QUAD} > {RESULT}")


@pytest.fixture
def canvas(registered) -> bpy.types.NodeTree:
    # Image, 3D, Retopology and Texture, with a mesh on the 3D card.
    bpy.ops.wm.read_homefile(use_empty=True)
    tree = ensure_canvas(bpy.data)
    low = tree.nodes.new("WF_CreateNodeRetopology")
    tree.links.new(card(tree, "Mesh").outputs[0], low.inputs[0])
    tree.links.new(low.outputs[0], card(tree, "Texture").inputs[0])
    card(tree, "Mesh").last_mesh = add_flag()
    return tree


@pytest.fixture
def script(scripted_engine, monkeypatch):
    def use(text: str) -> None:
        monkeypatch.setattr(state, "RETOPOLOGY_ENGINE", scripted_engine(text).files)

    return use


def card(tree: bpy.types.NodeTree, kind: str) -> bpy.types.Node:
    return next(node for node in tree.nodes if node.bl_idname == f"WF_CreateNode{kind}")


def add_flag() -> bpy.types.Object:
    mesh = bpy.data.meshes.new("Flag")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    obj = bpy.data.objects.new("Flag", mesh)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    return obj


def generate(tree: bpy.types.NodeTree) -> None:
    names = {"tree_name": tree.name, "node_name": card(tree, "Retopology").name}
    assert bpy.ops.wf_create.generate_low_poly(**names) == {"FINISHED"}


def finish_job() -> None:
    state.job.join(120)
    completion.poll()


def test_generate_puts_the_low_poly_in_the_place_of_the_hidden_high_poly(canvas, script):
    script(WORKS)
    node = card(canvas, "Retopology")
    node.low_poly.auto_mirror = False

    generate(canvas)
    assert node.running_here()
    finish_job()

    (low,) = cards.low_polys(node)
    assert (node.run_token, node.error) == ("", "")
    assert low.name == "Flag Retopology"
    assert cards.low_polys(card(canvas, "Texture")) == [low]
    assert cards.card_mesh(card(canvas, "Texture")).name == "Flag"
    assert bpy.data.objects["Flag"].hide_get()
    assert last_stage(canvas) is Stage.RETOPOLOGY


def test_generate_asks_for_what_the_card_says_whatever_is_on_the_mesh(canvas, script, tmp_path):
    asked = tmp_path / "asked"
    script(steps(trace=TRACED, place=f"echo $WF_TARGET_QUADS > {asked}; {QUAD} > {RESULT}"))
    node = card(canvas, "Retopology")
    node.low_poly.auto_quads = False
    node.low_poly.quads = 30_000
    node.low_poly.hard_edges = True
    node.low_poly.auto_mirror = False
    flag = bpy.data.objects["Flag"]
    settings = flag.wf_create_retopology
    # Slanted, so that no upright mirror fits it and the whole of it goes to the engine.
    flag.data.vertices.foreach_set("co", (0, 0, 0, 3, 0, 0, 4, 1, 0, 1, 1, 0))

    generate(canvas)
    finish_job()

    # No detail is smaller than these, so the engine starts with no more.
    assert asked.read_text().strip() == "30000"
    assert (settings.auto_quads, settings.quads, settings.hard_edges) == (False, 30_000, True)


@pytest.mark.parametrize("auto", [True, False])
def test_auto_mirror_reflects_only_the_sides_that_are_alike(canvas, script, auto):
    script(WORKS)
    flag = bpy.data.objects["Flag"]
    measure_sides(flag, read_surface(flag, bpy.context.evaluated_depsgraph_get()))
    alike = tuple(flag.wf_create_retopology.mirror)
    flag.wf_create_retopology.mirror = [not side for side in alike]
    card(canvas, "Retopology").low_poly.auto_mirror = auto

    generate(canvas)
    finish_job()

    assert any(alike)
    assert tuple(flag.wf_create_retopology.mirror) == (alike if auto else (False,) * 3)


def test_a_failed_run_is_told_on_the_card(canvas, script):
    script("exit 1")

    generate(canvas)
    finish_job()

    node = card(canvas, "Retopology")
    assert node.error
    assert node.run_token == ""
    assert cards.low_polys(node) == []


def test_generate_without_a_mesh_refuses(canvas):
    card(canvas, "Mesh").last_mesh = None

    with pytest.raises(RuntimeError, match="Generate a mesh on the wired 3D card"):
        generate(canvas)

    assert not state.job_running()


def test_the_texture_card_waits_for_the_low_poly(canvas, script):
    script(WORKS)
    texture = card(canvas, "Texture")
    high = cards.card_mesh(texture)
    assert "low poly" in cards.texture_blocked(texture, high)

    generate(canvas)
    finish_job()

    assert cards.texture_blocked(texture, high) is None


def test_selecting_a_card_shows_its_mesh_and_hides_the_other(canvas, script):
    script(WORKS)
    generate(canvas)
    finish_job()
    high = bpy.data.objects["Flag"]
    (low,) = cards.low_polys(card(canvas, "Texture"))

    for kind, shown, hidden in (("Mesh", high, low), ("Texture", low, high)):
        bpy.ops.wf_create.select_mesh(tree_name=canvas.name, node_name=card(canvas, kind).name)

        assert bpy.context.selected_objects == [shown]
        assert bpy.context.view_layer.objects.active == shown
        assert (shown.hide_get(), hidden.hide_get()) == (False, True)
