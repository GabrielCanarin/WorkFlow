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
    WF_CreateNodeMesh,
    WF_CreateNodeParts,
    WF_CreateNodeTexture,
    WF_CreateNodeViews,
    card_mesh,
    image_source,
    texture_blocked,
    view_source,
    wired_image,
)
from ..canvas.tree import find_canvas, last_stage, mark_stage
from ..core.flow import STAGES, Stage, flow_progress, stages_after
from ..services.part_cards import keep_whole, take_apart

PLAY_ID = "wf_create.play"
NEXT_STEP_ID = "wf_create.next_step"
PAUSE_ID = "wf_create.pause"
_TICK_SECONDS = 0.5
_BAR_UNITS = 12
_STAGE_CARDS = {
    Stage.PARTS: WF_CreateNodeParts,
    Stage.VIEWS: WF_CreateNodeViews,
    Stage.MESH: WF_CreateNodeMesh,
    Stage.TEXTURE: WF_CreateNodeTexture,
}


class Action(Enum):
    SUGGEST = auto()
    GENERATE = auto()


@dataclass
class _Step:
    node: str
    action: Action = Action.GENERATE
    token: str = ""
    # The 3D cards that run in one job with this one, so each model loads once.
    batch: tuple[str, ...] = ()

    @property
    def cards(self) -> tuple[str, ...]:
        return self.batch or (self.node,)


@dataclass
class Plan:
    tree: str
    stages: list[Stage]
    # Play draws one variation of each part.
    variations: int = 0
    steps: list[_Step] = field(default_factory=list)
    stages_total: int = 0
    # The cards the current stage started with, for the progress bar.
    stage_steps: int = 0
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
    # Cards of a stage that share a model run back to back: every suggestion before the drawings
    # (Parts), every 3D card in one job (it shapes them all, then refines them all).
    cards = [card.name for card in ordered_cards(tree, stage) if can_run(card, stage)]
    if not cards:
        return []
    if stage is Stage.MESH:
        return [_Step(cards[0], batch=tuple(cards))]
    if stage is Stage.PARTS:
        suggest = [name for name in cards if not tree.nodes[name].chosen_rows()]
        return [_Step(name, Action.SUGGEST) for name in suggest] + [_Step(name) for name in cards]
    return [_Step(name) for name in cards]


def start(tree: bpy.types.NodeTree, stages: list[Stage], variations: int = 0) -> None:
    global _plan  # noqa: PLW0603 - one plan runs at a time, like the engine job
    _plan = Plan(tree.name, stages, variations, stages_total=len(stages))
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
    plan.stage_steps = sum(len(step.cards) for step in plan.steps)
    plan.started = True
    return True


def _finished(tree: bpy.types.NodeTree, step: _Step) -> bool:
    # The card's own follow-up clears its run token when it has taken the engine's result.
    cards = [tree.nodes.get(name) for name in step.cards]
    return all(card is None or card.run_token != step.token for card in cards)


def _after(tree: bpy.types.NodeTree, plan: Plan, step: _Step) -> None:
    card = tree.nodes.get(step.node)
    if card is None or step.action is not Action.SUGGEST:
        return
    if card.chosen_rows():
        return
    plan.steps = [other for other in plan.steps if other.node != card.name]
    keep_whole(tree, card)


def _launch(tree: bpy.types.NodeTree, plan: Plan, step: _Step) -> bool:
    # Pressing the card's own button keeps one path for each card: its checks, its job and the
    # follow-up that takes the result, whether the user or Play starts it.
    card = tree.nodes.get(step.node)
    if card is None:
        return False
    idname, values = _button(card, step.action, plan.variations)
    if step.batch:
        values = {**values, "batch": "\n".join(step.batch)}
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


def progress() -> tuple[float, str] | None:
    # The bar on the header: the whole run so far, and the stage with the cards it is on.
    plan = _plan
    if plan is None:
        return None
    current = plan.steps[0] if plan.steps else None
    running = current.token if current is not None else ""
    fraction = state.job.snapshot().progress if state.generation_running(running) else 0.0
    left = sum(len(step.cards) for step in plan.steps)
    done = plan.stage_steps - left
    weight = len(current.cards) if current is not None else 1
    factor = flow_progress(
        plan.stages_total - len(plan.stages),
        plan.stages_total,
        done,
        plan.stage_steps,
        fraction * weight,
    )
    if plan.paused:
        return factor, "Paused"
    if not plan.stages or not plan.stage_steps:
        return factor, ""
    first = min(done + 1, plan.stage_steps)
    cards = f"{first}-{done + weight}" if weight > 1 else str(first)
    return factor, f"{plan.stages[0].label} {cards}/{plan.stage_steps}"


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
    shown = progress()
    if shown is not None:
        bar = layout.row()
        bar.ui_units_x = _BAR_UNITS
        bar.progress(factor=shown[0], type="BAR", text=shown[1])
    layout.separator_spacer()


classes = (WF_CREATE_OT_play, WF_CREATE_OT_next_step, WF_CREATE_OT_pause)


def register() -> None:
    bpy.types.NODE_HT_header.append(draw_header)


def unregister() -> None:
    bpy.types.NODE_HT_header.remove(draw_header)
    stop()
