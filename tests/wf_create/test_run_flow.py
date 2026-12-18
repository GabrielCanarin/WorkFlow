import bpy
import pytest
from blend_builders import save_image

from wf_create import state
from wf_create.canvas.tree import ensure_canvas, last_stage, mark_stage
from wf_create.core.flow import Stage
from wf_create.operators import run_flow
from wf_create.services.part_cards import set_images, take_apart

pytestmark = pytest.mark.blender


class FakeButtons:
    # Stands in for the cards' Generate buttons: each press starts a "run" the test then ends.
    def __init__(self, tree: bpy.types.NodeTree) -> None:
        self.tree = tree
        self.pressed: list[tuple[str, str, dict]] = []

    def operator(self, idname: str):
        def press(tree_name: str, node_name: str, **values) -> None:
            card = self.tree.nodes[node_name]
            card.run_token = f"run{len(self.pressed)}"
            self.pressed.append((idname, node_name, values))

        return press

    def finish(self, then=None) -> None:
        # The card's follow-up takes the result and clears its token, then the timer moves on.
        _, node_name, _ = self.pressed[-1]
        card = self.tree.nodes[node_name]
        if then is not None:
            then(card)
        card.run_token = ""
        run_flow.tick()


@pytest.fixture
def canvas(registered, tmp_path, monkeypatch):
    bpy.ops.wm.read_homefile(use_empty=True)
    tree = ensure_canvas(bpy.data)
    image = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeImage")
    image.image_path = str(save_image(tmp_path / "witch.png", 8, 8))
    buttons = FakeButtons(tree)
    monkeypatch.setattr(run_flow, "_operator", buttons.operator)
    monkeypatch.setattr(state, "job_running", lambda: False)
    monkeypatch.setattr(state, "free_engine_memory", lambda: None)
    yield tree, image, buttons
    run_flow.stop()


def kinds(tree: bpy.types.NodeTree) -> list[str]:
    return sorted(node.bl_idname for node in tree.nodes)


def test_play_replaces_the_untouched_3d_and_texture_cards_with_a_parts_card(canvas):
    tree, image, _ = canvas

    take_apart(tree)

    assert kinds(tree) == ["WF_CreateNodeImage", "WF_CreateNodeParts"]
    parts = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeParts")
    assert parts.inputs[0].links[0].from_node == image


def test_play_keeps_a_3d_card_that_already_made_a_mesh(canvas):
    tree, _, _ = canvas
    mesh_card = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeMesh")
    mesh_card.last_mesh = bpy.data.objects.new("Made", bpy.data.meshes.new("Made"))

    take_apart(tree)

    assert "WF_CreateNodeMesh" in kinds(tree)
    assert "WF_CreateNodeParts" in kinds(tree)


def test_play_leaves_an_image_that_already_feeds_a_parts_card(canvas):
    tree, _, _ = canvas
    take_apart(tree)
    before = kinds(tree)

    take_apart(tree)

    assert kinds(tree) == before


def test_cards_run_top_to_bottom(canvas):
    tree, _, _ = canvas
    low = tree.nodes.new("WF_CreateNodeMesh")
    low.location = (0.0, -500.0)
    high = tree.nodes.new("WF_CreateNodeMesh")
    high.location = (0.0, 500.0)

    names = [card.name for card in run_flow.ordered_cards(tree, Stage.MESH)]

    assert names[0] == high.name
    assert names[-1] == low.name


def test_play_suggests_parts_then_draws_one_variation_and_goes_on_to_views(canvas, tmp_path):
    tree, _, buttons = canvas

    run_flow.start(tree, list(Stage), variations=1)
    take_apart(tree)
    run_flow.tick()
    assert [press[0] for press in buttons.pressed] == ["wf_create.suggest_parts"]

    buttons.finish(lambda card: card.add_part("Dress"))
    assert buttons.pressed[-1][0] == "wf_create.generate_parts"
    assert buttons.pressed[-1][2] == {"variations": 1}

    def draw(card):
        part = tree.nodes.new("WF_CreateNodePart")
        tree.links.new(card.outputs[0], part.inputs[0])
        part.location = (card.location.x + 400, card.location.y)
        set_images(part, [save_image(tmp_path / "dress.png", 8, 8)])
        views = tree.nodes.new("WF_CreateNodeViews")
        tree.links.new(part.outputs[0], views.inputs[0])

    buttons.finish(draw)
    assert last_stage(tree) is Stage.PARTS
    assert buttons.pressed[-1][0] == "wf_create.generate_views"


def test_a_picture_with_nothing_to_take_apart_goes_whole_into_views_3d_and_texture(canvas):
    tree, image, buttons = canvas

    run_flow.start(tree, list(Stage), variations=1)
    take_apart(tree)
    run_flow.tick()
    buttons.finish()

    assert "WF_CreateNodeParts" not in kinds(tree)
    flow = image.outputs[0].links[0].to_node
    assert flow.bl_idname == "WF_CreateNodeViews"
    assert buttons.pressed[-1] == ("wf_create.generate_views", flow.name, {})


def test_next_step_runs_the_stage_after_the_last_one(canvas):
    tree, _, _ = canvas
    mark_stage(tree, Stage.VIEWS)

    stage = next(
        stage
        for stage in run_flow.stages_after(last_stage(tree))
        if run_flow.stage_steps(tree, stage)
    )

    assert stage is Stage.MESH


def shaped(card) -> None:
    card.shaped.glb = "mesh.glb"


def test_next_step_shapes_every_3d_card_before_refining_any(canvas):
    tree, image, buttons = canvas
    first = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeMesh")
    second = tree.nodes.new("WF_CreateNodeMesh")
    second.location = (0.0, -600.0)
    tree.links.new(image.outputs[0], second.inputs[0])

    run_flow.start(tree, [Stage.MESH])
    run_flow.tick()
    for _ in range(4):
        buttons.finish(shaped)

    assert [(name, values) for _, name, values in buttons.pressed] == [
        (first.name, {"step": "SHAPE"}),
        (second.name, {"step": "SHAPE"}),
        (first.name, {"step": "REFINE", "free_first": True}),
        (second.name, {"step": "REFINE", "free_first": False}),
    ]
    assert run_flow.current_plan() is None
    assert last_stage(tree) is Stage.MESH


def test_a_card_whose_shape_failed_is_not_refined(canvas):
    tree, image, buttons = canvas
    second = tree.nodes.new("WF_CreateNodeMesh")
    second.location = (0.0, -600.0)
    tree.links.new(image.outputs[0], second.inputs[0])

    run_flow.start(tree, [Stage.MESH])
    run_flow.tick()
    buttons.finish()
    buttons.finish(shaped)
    buttons.finish()

    assert [values["step"] for _, _, values in buttons.pressed] == ["SHAPE", "SHAPE", "REFINE"]
    assert buttons.pressed[-1][1] == second.name


def test_a_pause_during_a_refine_keeps_the_shapes_already_made(canvas, monkeypatch):
    tree, image, buttons = canvas
    second = tree.nodes.new("WF_CreateNodeMesh")
    second.location = (0.0, -600.0)
    tree.links.new(image.outputs[0], second.inputs[0])
    run_flow.start(tree, [Stage.MESH])
    run_flow.tick()
    buttons.finish(shaped)
    buttons.finish(shaped)
    monkeypatch.setattr(state, "generation_running", lambda token: True)
    job = type(
        "Job",
        (),
        {"cancel": lambda self: None, "abort": lambda self: None, "join": lambda self, t: None},
    )
    monkeypatch.setattr(state, "job", job())

    run_flow.pause()
    tree.nodes[buttons.pressed[-1][1]].run_token = ""
    run_flow.resume()
    run_flow.tick()

    assert [values["step"] for _, _, values in buttons.pressed] == [
        "SHAPE",
        "SHAPE",
        "REFINE",
        "REFINE",
    ]
    assert buttons.pressed[-1][1] == buttons.pressed[-2][1]


def test_pause_starts_the_interrupted_card_over_on_play(canvas, monkeypatch):
    tree, _, buttons = canvas
    run_flow.start(tree, [Stage.MESH])
    run_flow.tick()
    cancelled = []
    monkeypatch.setattr(state, "generation_running", lambda token: True)
    job = type(
        "Job",
        (),
        {
            "cancel": lambda self: cancelled.append(1),
            "abort": lambda self: None,
            "join": lambda self, timeout: None,
        },
    )
    monkeypatch.setattr(state, "job", job())

    run_flow.pause()
    card = tree.nodes[buttons.pressed[-1][1]]
    card.run_token = ""
    run_flow.tick()
    assert len(buttons.pressed) == 1
    run_flow.resume()
    run_flow.tick()

    assert cancelled == [1]
    assert [press[1] for press in buttons.pressed] == [card.name, card.name]


def test_the_header_bar_follows_the_stage_and_its_cards(canvas):
    tree, image, buttons = canvas
    next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeMesh").refine = False
    second = tree.nodes.new("WF_CreateNodeMesh")
    second.refine = False
    second.location = (0.0, -600.0)
    tree.links.new(image.outputs[0], second.inputs[0])
    run_flow.start(tree, [Stage.MESH, Stage.TEXTURE])
    run_flow.tick()

    first = run_flow.progress()
    buttons.finish()
    after_one = run_flow.progress()

    assert first == (0.0, "3D 1/2")
    assert after_one == (0.25, "3D 2/2")


def test_the_header_bar_says_when_the_run_is_paused(canvas):
    tree, _, _ = canvas
    run_flow.start(tree, [Stage.MESH])
    run_flow.tick()

    run_flow.pause()

    assert run_flow.progress()[1] == "Paused"


def test_no_bar_without_a_run(canvas):
    assert run_flow.progress() is None


def test_play_suggests_every_part_before_drawing_any(canvas, tmp_path):
    tree, image, _ = canvas
    take_apart(tree)
    other = tree.nodes.new("WF_CreateNodeImage")
    other.image_path = str(save_image(tmp_path / "fox.png", 8, 8))
    other.location = (image.location.x, image.location.y - 800)
    take_apart(tree)

    steps = run_flow.stage_steps(tree, Stage.PARTS)

    assert [step.action.name for step in steps] == ["SUGGEST", "SUGGEST", "GENERATE", "GENERATE"]
