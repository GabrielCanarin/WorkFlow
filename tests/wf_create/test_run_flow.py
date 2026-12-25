from pathlib import Path
from types import SimpleNamespace

import bpy
import pytest
from blend_builders import save_image

from wf_create import state
from wf_create.canvas.tree import ensure_canvas, last_stage, mark_stage
from wf_create.core.flow import STAGES, Stage
from wf_create.core.sides import View
from wf_create.operators import run_flow
from wf_create.operators.generate import shape_stamp
from wf_create.operators.suggest_parts import NOTHING_TO_TAKE_APART
from wf_create.services.keep_files import keep_references
from wf_create.services.part_cards import keep_whole, set_images, take_apart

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


class FakeJob:
    # The engine job while a card runs: Pause and Stop cancel it; the bar reads its progress.
    def __init__(self, cancelled: list[int]) -> None:
        self.cancelled = cancelled

    def cancel(self) -> None:
        self.cancelled.append(1)

    def snapshot(self) -> SimpleNamespace:
        return SimpleNamespace(progress=0.0)

    def abort(self) -> None:
        pass

    def join(self, timeout: float) -> None:
        pass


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


def test_play_leaves_an_image_whose_flow_already_made_a_mesh(canvas):
    tree, _, _ = canvas
    mesh_card = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeMesh")
    mesh_card.last_mesh = bpy.data.objects.new("Made", bpy.data.meshes.new("Made"))

    take_apart(tree)

    assert "WF_CreateNodeMesh" in kinds(tree)
    assert "WF_CreateNodeParts" not in kinds(tree)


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

    run_flow.start(tree, list(STAGES), from_image=True)
    run_flow.tick()
    assert [press[0] for press in buttons.pressed] == ["wf_create.suggest_parts"]

    buttons.finish(lambda card: card.add_part("Dress"))
    assert buttons.pressed[-1][0] == "wf_create.generate_parts"
    assert buttons.pressed[-1][2] == {}
    assert tree.nodes[buttons.pressed[-1][1]].variations == 1

    def draw(card):
        part = tree.nodes.new("WF_CreateNodePart")
        tree.links.new(card.outputs[0], part.inputs[0])
        part.location = (card.location.x + 400, card.location.y)
        set_images(part, [save_image(tmp_path / "dress.png", 8, 8)])
        views = tree.nodes.new("WF_CreateNodeViews")
        views.slot(View.BACK).use = True
        tree.links.new(part.outputs[0], views.inputs[0])

    buttons.finish(draw)
    assert last_stage(tree) is Stage.PARTS
    assert buttons.pressed[-1][0] == "wf_create.generate_views"


def nothing_found(card) -> None:
    card.error = NOTHING_TO_TAKE_APART


def test_a_picture_with_nothing_to_take_apart_goes_whole_into_views_3d_and_texture(canvas):
    tree, image, buttons = canvas

    run_flow.start(tree, list(STAGES), from_image=True)
    run_flow.tick()
    buttons.finish(nothing_found)

    assert "WF_CreateNodeParts" not in kinds(tree)
    flow = image.outputs[0].links[0].to_node
    assert flow.bl_idname == "WF_CreateNodeViews"
    # A new Views card ticks no view, so the flow goes straight on to 3D.
    assert buttons.pressed[-1][0] == "wf_create.generate"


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
    # What the card's follow-up keeps once Play shaped its mesh.
    image = next(node for node in card.id_data.nodes if node.bl_idname == "WF_CreateNodeImage")
    glb = Path(image.image_path).with_name(f"{card.name}.glb")
    glb.write_bytes(b"glb")
    card.shaped.glb = str(glb)
    card.shaped.stamp = shape_stamp(card)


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
    monkeypatch.setattr(state, "job", FakeJob([]))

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
    monkeypatch.setattr(state, "job", FakeJob(cancelled))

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


def in_scene(name: str) -> bpy.types.Object:
    obj = bpy.data.objects.new(name, bpy.data.meshes.new(name))
    bpy.context.scene.collection.objects.link(obj)
    return obj


def test_cards_that_made_their_result_are_skipped(canvas):
    tree, image, _ = canvas
    made = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeMesh")
    made.last_mesh = in_scene("Made")
    fresh = tree.nodes.new("WF_CreateNodeMesh")
    fresh.refine = False
    tree.links.new(image.outputs[0], fresh.inputs[0])

    steps = run_flow.stage_steps(tree, Stage.MESH)

    assert [(step.node, step.action.name) for step in steps] == [(fresh.name, "SHAPE")]


def test_a_painted_mesh_is_not_painted_again(canvas):
    tree, _, _ = canvas
    mesh_card = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeMesh")
    mesh_card.last_mesh = in_scene("Made")
    assert run_flow.stage_steps(tree, Stage.TEXTURE)

    material = bpy.data.materials.new("M_Made")
    material["wf_texture"] = "owner"
    mesh_card.last_mesh.data.materials.append(material)

    assert run_flow.stage_steps(tree, Stage.TEXTURE) == []


def test_a_parts_card_with_some_parts_drawn_draws_only_the_rest(canvas):
    tree, _, _ = canvas
    take_apart(tree)
    parts = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeParts")
    for name in ("Dress", "Hat", "Boots"):
        parts.add_part(name)
    parts.items[0].card = tree.nodes.new("WF_CreateNodePart").uid

    steps = run_flow.stage_steps(tree, Stage.PARTS)

    assert [step.row for step in steps] == [1, 2]
    assert run_flow._button(parts, steps[0]) == ("wf_create.generate_parts", {"index": 1})


def test_a_shaped_card_only_refines(canvas):
    tree, _, _ = canvas
    mesh_card = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeMesh")
    shaped(mesh_card)

    steps = run_flow.stage_steps(tree, Stage.MESH)

    assert [step.action.name for step in steps] == ["REFINE"]


def test_a_shape_made_from_another_picture_is_made_again(canvas, tmp_path):
    tree, image, _ = canvas
    mesh_card = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeMesh")
    shaped(mesh_card)
    image.image_path = str(save_image(tmp_path / "fox.png", 8, 8))

    steps = run_flow.stage_steps(tree, Stage.MESH)

    assert [step.action.name for step in steps] == ["SHAPE", "REFINE"]


def test_a_shape_stays_ready_once_saving_keeps_its_picture_beside_the_blend(canvas, tmp_path):
    tree, _, _ = canvas
    mesh_card = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeMesh")
    shaped(mesh_card)

    keep_references(tree, tmp_path / "project" / "witch.blend", [tmp_path])
    bpy.ops.wm.save_as_mainfile(filepath=str(tmp_path / "project" / "witch.blend"))

    steps = run_flow.stage_steps(tree, Stage.MESH)
    assert [step.action.name for step in steps] == ["REFINE"]


def test_a_shape_whose_file_is_gone_is_made_again(canvas):
    tree, _, _ = canvas
    mesh_card = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeMesh")
    shaped(mesh_card)
    Path(mesh_card.shaped.glb).unlink()

    steps = run_flow.stage_steps(tree, Stage.MESH)

    assert [step.action.name for step in steps] == ["SHAPE", "REFINE"]


def test_the_running_card_is_lit_until_it_finishes(canvas):
    tree, _, buttons = canvas
    mesh_card = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeMesh")
    mesh_card.refine = False
    run_flow.start(tree, [Stage.MESH])
    run_flow.tick()

    assert mesh_card.use_custom_color
    buttons.finish()
    assert not mesh_card.use_custom_color


def test_play_has_nothing_to_run_once_every_card_made_its_result(canvas):
    tree, _, _ = canvas
    mesh_card = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeMesh")
    mesh_card.last_mesh = in_scene("Made")
    material = bpy.data.materials.new("M_Made")
    material["wf_texture"] = "owner"
    mesh_card.last_mesh.data.materials.append(material)

    assert not run_flow._anything_to_run(tree)


def test_stop_forgets_the_run_and_cancels_the_running_card(canvas, monkeypatch):
    tree, _, _ = canvas
    mesh_card = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeMesh")
    mesh_card.refine = False
    run_flow.start(tree, [Stage.MESH])
    run_flow.tick()
    cancelled = []
    monkeypatch.setattr(state, "generation_running", lambda token: True)
    monkeypatch.setattr(state, "job", FakeJob(cancelled))

    run_flow.finish()

    assert cancelled == [1]
    assert run_flow.current_plan() is None
    assert not mesh_card.use_custom_color


def test_a_failed_suggestion_keeps_the_parts_card_and_its_message(canvas):
    tree, _, buttons = canvas
    run_flow.start(tree, [Stage.PARTS], from_image=True)
    run_flow.tick()

    buttons.finish(lambda card: setattr(card, "error", "The engine stopped answering."))

    parts = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeParts")
    assert parts.error == "The engine stopped answering."
    assert [press[0] for press in buttons.pressed] == ["wf_create.suggest_parts"]
    assert run_flow.current_plan() is None


def test_a_parts_card_of_the_user_stays_when_nothing_is_found(canvas):
    tree, image, buttons = canvas
    take_apart(tree)
    parts = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeParts")
    run_flow.start(tree, [Stage.PARTS], from_image=True)
    run_flow.tick()

    buttons.finish(nothing_found)

    assert parts.name in tree.nodes
    assert image.outputs[0].links[0].to_node == parts


def test_a_pause_after_the_card_finished_does_not_run_it_again(canvas, monkeypatch):
    tree, _, buttons = canvas
    mesh_card = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeMesh")
    mesh_card.refine = False
    run_flow.start(tree, [Stage.MESH])
    run_flow.tick()
    monkeypatch.setattr(state, "generation_running", lambda token: False)

    run_flow.pause()
    mesh_card.run_token = ""
    run_flow.resume()
    run_flow.tick()

    assert len(buttons.pressed) == 1
    assert run_flow.current_plan() is None


def test_opening_another_file_forgets_the_run(canvas):
    tree, _, _ = canvas
    run_flow.start(tree, [Stage.MESH])
    run_flow.tick()

    run_flow.before_load()

    assert run_flow.current_plan() is None
    assert run_flow.before_load in bpy.app.handlers.load_pre


def add_retopology(tree: bpy.types.NodeTree) -> tuple[bpy.types.Node, bpy.types.Node]:
    # Between the 3D card and the Texture card.
    mesh_card = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeMesh")
    texture = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeTexture")
    card = tree.nodes.new("WF_CreateNodeRetopology")
    tree.links.new(mesh_card.outputs[0], card.inputs[0])
    tree.links.new(card.outputs[0], texture.inputs[0])
    return mesh_card, card


def test_play_makes_the_low_poly_before_the_texture(canvas):
    tree, _, buttons = canvas
    mesh_card, _ = add_retopology(tree)
    high = in_scene("Made")
    mesh_card.last_mesh = high

    def low_poly(_card) -> None:
        low = in_scene("Made Retopology")
        low.wf_create_retopology.source = high
        high.wf_create_retopology.result = low

    run_flow.start(tree, list(STAGES))
    run_flow.tick()
    buttons.finish(low_poly)

    assert [press[0] for press in buttons.pressed] == [
        "wf_create.generate_low_poly",
        "wf_create.generate_texture",
    ]
    assert run_flow.stage_steps(tree, Stage.RETOPOLOGY) == []


def test_a_new_low_poly_of_a_painted_mesh_still_needs_its_texture(canvas):
    tree, _, _ = canvas
    mesh_card, _ = add_retopology(tree)
    high, low = in_scene("Made"), in_scene("Made Retopology")
    mesh_card.last_mesh = high
    low.wf_create_retopology.source = high
    high.wf_create_retopology.result = low
    material = bpy.data.materials.new("M_Made")
    material["wf_texture"] = "owner"
    high.data.materials.append(material)

    assert run_flow.stage_steps(tree, Stage.TEXTURE)
    low.data.materials.append(material)
    assert run_flow.stage_steps(tree, Stage.TEXTURE) == []


def test_play_keeps_the_low_poly_when_it_takes_the_image_apart(canvas):
    tree, image, _ = canvas
    _, card = add_retopology(tree)
    card.low_poly.quads = 3_000

    (parts,) = take_apart(tree)
    kept = parts.makes_low_poly, parts.low_poly.quads
    keep_whole(tree, parts)

    assert kept == (True, 3_000)
    assert kinds(tree) == [
        "WF_CreateNodeImage",
        "WF_CreateNodeMesh",
        "WF_CreateNodeRetopology",
        "WF_CreateNodeTexture",
        "WF_CreateNodeViews",
    ]
    again = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeRetopology")
    assert again.low_poly.quads == 3_000
    assert image.outputs[0].links
