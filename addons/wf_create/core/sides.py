# The four sides of an object the Views and 3D cards work with.
from collections.abc import Sequence
from enum import StrEnum


class View(StrEnum):
    # Walking around the object from its front, to the viewer's right first. Pixal3D poses the mesh
    # to the first view in this order, and names the sides from the object's own point of view.
    FRONT = "FRONT"
    RIGHT = "RIGHT"
    BACK = "BACK"
    LEFT = "LEFT"

    @property
    def label(self) -> str:
        return {"FRONT": "Front", "RIGHT": "Right", "BACK": "Back", "LEFT": "Left"}[self.value]

    @property
    def pixal_input(self) -> str:
        # The viewer's right of the object is the object's own left.
        return {"FRONT": "front", "RIGHT": "left", "BACK": "back", "LEFT": "right"}[self.value]


VIEW_ORDER = tuple(View)


def ordered(views: Sequence[View]) -> tuple[View, ...]:
    return tuple(view for view in VIEW_ORDER if view in views)
