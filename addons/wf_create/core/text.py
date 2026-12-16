# Splits a card message into lines that fit the card, since Blender cuts a long label with "...".
import textwrap

# About how wide one character of Blender's interface font is, at UI scale 1.
CHARACTER_WIDTH = 7.0
_ICON_WIDTH = 30.0


def wrap_lines(text: str, width: float) -> list[str]:
    if width <= 0:
        raise ValueError(f"Width must be positive, got {width}.")
    characters = max(int((width - _ICON_WIDTH) / CHARACTER_WIDTH), 10)
    return textwrap.wrap(text, characters) or [""]
