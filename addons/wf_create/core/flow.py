# The canvas runs in stages, one card type at a time: Parts, then Views, 3D and Texture. Play runs
# them all; Next Step runs the stage after the last one that ran, by Play or by hand.
from enum import IntEnum


class Stage(IntEnum):
    PARTS = 0
    VIEWS = 1
    MESH = 2
    TEXTURE = 3


STAGES = tuple(Stage)


def next_stage(last: Stage | None) -> Stage:
    # After the Texture stage the flow starts over.
    if last is None or last is Stage.TEXTURE:
        return Stage.PARTS
    return Stage(last + 1)


def stages_after(last: Stage | None) -> tuple[Stage, ...]:
    # Every stage once, the next one first: Next Step tries them in this order until one has cards.
    first = next_stage(last)
    return STAGES[first:] + STAGES[:first]


def read_stage(value: object) -> Stage | None:
    # A stage stored on the canvas, or None for a canvas that never ran one.
    try:
        return Stage(int(value))
    except (TypeError, ValueError):
        return None
