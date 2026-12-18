# Play, Next Step and Pause on the canvas header. Play runs the whole flow, stage by stage; Next
# Step runs every card of the stage after the last one that ran. Each card runs through its own
# Generate button, one at a time; a timer starts the next one once the last has finished.
from dataclasses import dataclass, field
from enum import Enum, auto

import bpy

from .. import redraw, state
from ..canvas.cards import (
    GENERATE_ID,
    GENERATE_PARTS_ID,
    GENERATE_TEXTURE_ID,
    GENERATE_VIEWS_ID,
    SUGGEST_PARTS_ID,
    TREE_ID,
    WF_CreateNodeImage,
    WF_CreateNodeMesh,
    WF_CreateNodeParts,
    WF_CreateNodeTexture,
    WF_CreateNodeViews,
    card_mesh,
    image_source,
    texture_blocked,
    upstream,
    view_source,
    wired_image,
)
from ..canvas.tree import find_canvas, last_stage, mark_stage
from ..core.flow import STAGES, Stage, stages_after
from ..services.part_cards import add_flow

PLAY_ID = "wf_create.play"
NEXT_STEP_ID = "wf_create.next_step"
PAUSE_ID = "wf_create.pause"
_TICK_SECONDS = 0.5
_STAGE_CARDS = {
    Stage.PARTS: WF_CreateNodeParts,
    Stage.VIEWS: WF_CreateNodeViews,
    Stage.MESH: WF_CreateNodeMesh,
    Stage.TEXTURE: WF_CreateNodeTexture,
}
_PARTS_GAP = 60.0


class Action(Enum):
    SUGGEST = auto()
    GENERATE = auto()


@dataclass
class _Step:
    node: str
    action: Action = Action.GENERATE
    token: str = ""


@dataclass
class Plan:
    tree: str
    stages: list[Stage]
    # Play draws one variation of each part.
    variations: int = 0
    steps: list[_Step] = field(default_factory=list)
    started: bool = False
    paused: bool = False
    # The engine memory is freed once the cancelled card has stopped.
    free_memory: bool = False


# Like state.job, the one plan lives across operator calls; it holds names, never datablocks.
_plan: Plan | None = None


def current_plan() -> Plan | None:
    return _plan


def ordered_cards(tree: bpy.types.NodeTree, stage: Stage) -> list[bpy.types.Node]:
    # Top to bottom, then left to right, as the cards sit on the canvas.
    kind = _STAGE_CARDS[stage]
    cards = [node for node in tree.nodes if isinstance(node, kind)]
    return sorted(cards, key=lambda node: (-node.location.y, node.location.x))


def can_run(card: bpy.types.Node, stage: Stage) -> bool:
    try:
        if stage is Stage.PARTS:
            image_source(wired_image(card))
        elif stage is Stage.VIEWS:
            source = view_source(card)
            if source is None or not card.wanted():
                return False
            image_source(source)
        elif stage is Stage.MESH:
            image_source(wired_image(card))
        else:
            return texture_blocked(card, card_mesh(card)) is None
    except ValueError:
        return False
    return True


def stage_steps(tree: bpy.types.NodeTree, stage: Stage) -> list[_Step]:
    steps = []
    for card in ordered_cards(tree, stage):
        if not can_run(card, stage):
            continue
        if stage is Stage.PARTS and not card.chosen_rows():
            steps.append(_Step(card.name, Action.SUGGEST))
        steps.append(_Step(card.name))
    return steps


def take_apart(tree: bpy.types.NodeTree) -> None:
    # Play starts from an image: each Image card without a Parts card gets one, in place of the
    # 3D and Texture cards a new canvas starts with, as long as they have made nothing yet.
    images = [node for node in tree.nodes if isinstance(node, WF_CreateNodeImage)]
    for image in images:
        if not image.image_path or _flows_into(image, WF_CreateNodeParts):
            continue
        flow = _untouched_flow(image)
        if flow:
            location = tuple(flow[0].location)
        else:
            location = (image.location.x + image.width + _PARTS_GAP, image.location.y)
        for card in flow:
            tree.nodes.remove(card)
        parts = tree.nodes.new(WF_CreateNodeParts.bl_idname)
        parts.location = location
        tree.links.new(image.outputs[0], parts.inputs[0])


def _flows_into(card: bpy.types.Node, kind: type) -> bool:
    return any(isinstance(link.to_node, kind) for link in card.outputs[0].links)


def _untouched_flow(image: bpy.types.Node) -> list[bpy.types.Node]:
    # The image's 3D card with nothing made yet and its Texture card, when they are all it feeds.
    links = image.outputs[0].links
    if len(links) != 1 or not isinstance(links[0].to_node, WF_CreateNodeMesh):
        return []
    mesh = links[0].to_node
    if mesh.last_mesh is not None:
        return []
    after = [link.to_node for link in mesh.outputs[0].links]
    if not all(isinstance(card, WF_CreateNodeTexture) for card in after):
        return []
    return [mesh, *after]


def start(tree: bpy.types.NodeTree, stages: list[Stage], variations: int = 0) -> None:
    global _plan  # noqa: PLW0603 - one plan runs at a time, like the engine job
    _plan = Plan(tree.name, stages, variations)
    if not bpy.app.timers.is_registered(tick):
        bpy.app.timers.register(tick, first_interval=0.0, persistent=True)


def stop() -> None:
    global _plan  # noqa: PLW0603 - one plan runs at a time, like the engine job
    _plan = None
    if bpy.app.timers.is_registered(tick):
        bpy.app.timers.unregister(tick)
    # The header still shows the plan running until something redraws it.
    redraw.redraw_all()


def pause() -> None:
    if _plan is None or _plan.paused:
        return
    _plan.paused = True
    if _plan.steps and _plan.steps[0].token and state.generation_running(_plan.steps[0].token):
        state.job.cancel()
        _plan.free_memory = True
    elif not state.job_running():
        state.free_engine_memory()
    # The interrupted card starts over when Play comes back.
    if _plan.steps:
        _plan.steps[0].token = ""


def resume() -> None:
    if _plan is not None:
        _plan.paused = False


def tick() -> float | None:
    plan = _plan
    if plan is None:
        return None
    if state.job_running():
        return _TICK_SECONDS
    tree = bpy.data.node_groups.get(plan.tree)
    if tree is None or not _advance(tree, plan):
        stop()
        return None
    return _TICK_SECONDS


def _advance(tree: bpy.types.NodeTree, plan: Plan) -> bool:
    # Moves the plan on by one card; False once every stage has run.
    if plan.paused:
        if plan.free_memory:
            plan.free_memory = False
            state.free_engine_memory()
        return True
    if plan.steps and plan.steps[0].token:
        if not _finished(tree, plan.steps[0]):
            return True
        _after(tree, plan, plan.steps.pop(0))
    while plan.steps or _next_stage(tree, plan):
        if _launch(tree, plan, plan.steps[0]):
            return True
        plan.steps.pop(0)
    return False


def _next_stage(tree: bpy.types.NodeTree, plan: Plan) -> bool:
    if plan.started:
        mark_stage(tree, plan.stages.pop(0))
        plan.started = False
    if not plan.stages:
        return False
    if plan.stages[0] is Stage.PARTS and plan.variations:
        take_apart(tree)
    plan.steps = stage_steps(tree, plan.stages[0])
    plan.started = True
    return True


def _finished(tree: bpy.types.NodeTree, step: _Step) -> bool:
    # The card's own follow-up clears its run token when it has taken the engine's result.
    card = tree.nodes.get(step.node)
    return card is None or card.run_token != step.token


def _after(tree: bpy.types.NodeTree, plan: Plan, step: _Step) -> None:
    card = tree.nodes.get(step.node)
    if card is None or step.action is not Action.SUGGEST:
        return
    if card.chosen_rows():
        return
    # Nothing to take apart: the image goes whole into Views, 3D and Texture.
    image = upstream(card, WF_CreateNodeImage)
    plan.steps = [other for other in plan.steps if other.node != card.name]
    tree.nodes.remove(card)
    if image is not None and not image.outputs[0].links:
        add_flow(tree, image)


def _launch(tree: bpy.types.NodeTree, plan: Plan, step: _Step) -> bool:
    card = tree.nodes.get(step.node)
    if card is None:
        return False
    idname, values = _button(card, step.action, plan.variations)
    operator = _operator(idname)
    names = {"tree_name": tree.name, "node_name": card.name}
    try:
        operator(**names, **values)
    except RuntimeError as error:
        card.error = str(error).removeprefix("Error: ").strip()
        return False
    step.token = card.run_token
    return bool(step.token)


def _button(card: bpy.types.Node, action: Action, variations: int) -> tuple[str, dict]:
    if action is Action.SUGGEST:
        return SUGGEST_PARTS_ID, {}
    if isinstance(card, WF_CreateNodeParts):
        return GENERATE_PARTS_ID, {"variations": variations}
    if isinstance(card, WF_CreateNodeViews):
        return GENERATE_VIEWS_ID, {}
    if isinstance(card, WF_CreateNodeMesh):
        return GENERATE_ID, {}
    return GENERATE_TEXTURE_ID, {}


def _operator(idname: str) -> object:
    group, name = idname.split(".")
    return getattr(getattr(bpy.ops, group), name)


def _canvas(context: bpy.types.Context) -> bpy.types.NodeTree | None:
    space = context.space_data
    tree = getattr(space, "edit_tree", None)
    if tree is not None and tree.bl_idname == TREE_ID:
        return tree
    return find_canvas(context.blend_data)


def _refusal(tree: bpy.types.NodeTree | None) -> str | None:
    if tree is None:
        return "Open the Create 3D canvas first."
    if state.session is None or state.job is None:
        return "Start the engine in the side panel first."
    if _plan is not None or state.job_running():
        return "The canvas is already running."
    return None


class WF_CREATE_OT_play(bpy.types.Operator):
    bl_idname = PLAY_ID
    bl_label = "Play"
    bl_description = (
        "Run the whole flow: parts (one variation each), views, 3D and texture; "
        "after a pause, carry on where it stopped"
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        if _plan is not None and _plan.paused:
            resume()
            return {"FINISHED"}
        tree = _canvas(context)
        refusal = _refusal(tree)
        if refusal is not None:
            self.report({"ERROR"}, refusal)
            return {"CANCELLED"}
        start(tree, list(STAGES), variations=1)
        return {"FINISHED"}


class WF_CREATE_OT_next_step(bpy.types.Operator):
    bl_idname = NEXT_STEP_ID
    bl_label = "Next Step"
    bl_description = (
        "Run every card of the next type in the flow, after the last type that ran; "
        "after a pause, carry on where it stopped"
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        if _plan is not None and _plan.paused:
            resume()
            return {"FINISHED"}
        tree = _canvas(context)
        refusal = _refusal(tree)
        if refusal is not None:
            self.report({"ERROR"}, refusal)
            return {"CANCELLED"}
        stage = next(
            (stage for stage in stages_after(last_stage(tree)) if stage_steps(tree, stage)), None
        )
        if stage is None:
            self.report({"ERROR"}, "No card can run yet.")
            return {"CANCELLED"}
        start(tree, [stage])
        return {"FINISHED"}


class WF_CREATE_OT_pause(bpy.types.Operator):
    bl_idname = PAUSE_ID
    bl_label = "Pause"
    bl_description = "Stop the running card and free the graphics card; Play carries on from it"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _plan is not None and not _plan.paused

    def execute(self, context: bpy.types.Context) -> set[str]:
        pause()
        return {"FINISHED"}


def draw_header(header: bpy.types.Header, context: bpy.types.Context) -> None:
    space = context.space_data
    if getattr(space, "tree_type", None) != TREE_ID:
        return
    layout = header.layout
    layout.separator_spacer()
    row = layout.row(align=True)
    paused = _plan is not None and _plan.paused
    running = _plan is not None and not paused
    play = row.row(align=True)
    play.enabled = not running
    play.operator(PLAY_ID, text="", icon="PLAY")
    play.operator(NEXT_STEP_ID, text="", icon="FRAME_NEXT")
    row.operator(PAUSE_ID, text="", icon="PAUSE", depress=paused)
    layout.separator_spacer()


classes = (WF_CREATE_OT_play, WF_CREATE_OT_next_step, WF_CREATE_OT_pause)


def register() -> None:
    bpy.types.NODE_HT_header.append(draw_header)


def unregister() -> None:
    bpy.types.NODE_HT_header.remove(draw_header)
    stop()
