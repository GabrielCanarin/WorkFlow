# What the Parts card asks the image editor: one plain template per kind of part, never per
# subject, so a witch, a car and a lantern share the same few sentences (real PC tests: short
# prompts fail and subject-specific ones only work on the subjects they were written for).
import re
from dataclasses import dataclass
from enum import Enum

MAX_SUGGESTED = 8
_MAX_NAME_LENGTH = 40
_MAX_SUBJECT_LENGTH = 40


class Kind(Enum):
    PERSON = "PERSON"
    CREATURE = "CREATURE"
    OBJECT = "OBJECT"


class Role(Enum):
    BODY = "body"
    HEAD = "head"
    HAIR = "hair"
    ITEM = "item"


@dataclass(frozen=True)
class Subject:
    name: str
    kind: Kind


@dataclass(frozen=True)
class Suggestion:
    subject: Subject | None
    names: tuple[str, ...]


SUGGEST_PROMPT = (
    "First line: what the main subject is in 2 to 4 English words, then ' | ', then PERSON if it "
    "is a human or humanoid character, CREATURE if it is an animal or another creature, otherwise "
    "OBJECT. Then list the separate parts of the main subject that a 3D artist would model as "
    "their own pieces: for a person or creature only what could be taken off it (what it wears, "
    "carries or holds, and its hair); for an object its solid pieces (for example shell, wheels, "
    "windows, handles). Never list anatomy (arms, legs, wings, tail, beak, eyes, ears, horns) or "
    "surface details (runes, engravings, patterns, logos). If nothing can be taken off, write "
    f"nothing after the first line. Answer with one short English name per line, at most "
    f"{MAX_SUGGESTED} lines, no colors, no numbering, no extra words."
)
# The model lists anatomy and surface details even when told not to (real PC tests), so the code
# drops a name whose last word is one of them.
_ANATOMY = frozenset(
    [
        "arm",
        "arms",
        "leg",
        "legs",
        "foot",
        "feet",
        "hand",
        "hands",
        "finger",
        "fingers",
        "toe",
        "toes",
        "wing",
        "wings",
        "tail",
        "tails",
        "beak",
        "eye",
        "eyes",
        "ear",
        "ears",
        "horn",
        "horns",
        "claw",
        "claws",
        "paw",
        "paws",
        "fur",
        "tooth",
        "teeth",
        "tentacle",
        "tentacles",
        "antenna",
        "antennae",
        "antennas",
        "nose",
        "mouth",
        "whisker",
        "whiskers",
        "fin",
        "fins",
        "scale",
        "scales",
        "feather",
        "feathers",
        "neck",
        "torso",
        "belly",
        "skin",
        "abdomen",
        "thorax",
    ]
)
_DETAILS = frozenset(
    [
        "rune",
        "runes",
        "engraving",
        "engravings",
        "carving",
        "carvings",
        "pattern",
        "patterns",
        "logo",
        "logos",
        "decal",
        "decals",
        "stitching",
        "marking",
        "markings",
        "texture",
        "textures",
    ]
)
# The model skips the body even when asked (real PC tests), so the code adds what a kind needs.
_ADDED = {
    Kind.PERSON: ("Body", "Head", "Hair"),
    Kind.CREATURE: ("Body",),
    Kind.OBJECT: ("Main body",),
}
_ROLE_NAMES = {
    Role.BODY: {"body", "base body", "bare body", "full body", "main body", "corpo"},
    Role.HEAD: {"head", "face", "bald head", "cabeça", "cabeca", "rosto"},
    Role.HAIR: {"hair", "hairstyle", "cabelo"},
}
# Colour words pull the editor to that colour even when the image disagrees (a dark dress named
# "green dress" came out green), so prompts name parts without them.
_COLORS = re.compile(
    r"\b(?:black|white|gr[ae]y|silver|gold(?:en)?|red|crimson|orange|yellow|green|blue|navy|"
    r"purple|violet|pink|brown|beige|tan|dark|light|bright|pale)\b",
    re.IGNORECASE,
)
_LIST_MARK = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")
# Naming the back, even to forbid it, turned most bodies and dresses around (real PC tests);
# asking for the front view keeps them facing the camera, but it also turned a car seen from
# three quarters to face the camera, so objects only keep their view.
_LOOK = (
    " Show it large and centered. Pure white background, soft even light, no shadow, no floor, "
    "no text."
)


def _view(subject: Subject) -> str:
    front = "" if subject.kind is Kind.OBJECT else " front"
    return f" Keep exactly the same{front} view and camera angle as image 1." + _LOOK


def part_role(name: str) -> Role:
    key = " ".join(name.lower().split())
    return next((role for role, names in _ROLE_NAMES.items() if key in names), Role.ITEM)


def plain_name(name: str) -> str:
    return " ".join(_COLORS.sub(" ", name).split()) or name.strip()


def guess_subject(names: tuple[str, ...]) -> Subject:
    # Rows typed by hand with no suggestion: a body, head or hair row means a character.
    person = any(part_role(name) is not Role.ITEM for name in names)
    return Subject("character", Kind.PERSON) if person else Subject("object", Kind.OBJECT)


def uses_base_body(name: str, subject: Subject) -> bool:
    return subject.kind is Kind.PERSON and part_role(name) is Role.BODY


def needs_cleanup(name: str, subject: Subject) -> bool:
    return subject.kind is not Kind.OBJECT and part_role(name) is Role.ITEM


def cleanup_prompt(name: str, subject: Subject) -> str:
    # Worn items drawn in the pose kept hands in open sleeves and skin in cutouts in about half of
    # the variations; a second edit of the drawn item removes them and keeps the rest (real PC).
    part = plain_name(name)
    return (
        f"Image 1 shows {_a(part)} on an invisible {subject.name}. Erase every visible bit of "
        "skin and body: the hands at the ends of the sleeves, and any skin, arms, legs or feet at "
        "the neckline, shoulders, cutouts or openings. Each opening ends empty and dark, and "
        f"where skin was, show the inside lining of the {part}. Change nothing else: the same "
        "pose, sleeves, shape, design, colors and details." + _view(subject)
    )


def part_prompt(name: str, subject: Subject, known: tuple[str, ...] = ()) -> str:
    part = plain_name(name)
    others = _others(part, subject, known)
    role = part_role(name)
    if role is Role.BODY:
        return _body(subject, others)
    if role is Role.HEAD and subject.kind is not Kind.OBJECT:
        return _head(subject)
    if role is Role.HAIR and subject.kind is not Kind.OBJECT:
        return _hair(subject)
    if subject.kind is Kind.OBJECT:
        return _piece(part, subject, others)
    return _worn(part, subject, others)


def _others(part: str, subject: Subject, known: tuple[str, ...]) -> list[str]:
    seen = {part.lower()}
    others = []
    for name in known:
        plain = plain_name(name)
        if not plain or plain.lower() in seen:
            continue
        if subject.kind is not Kind.OBJECT and part_role(name) in {Role.BODY, Role.HEAD}:
            continue
        seen.add(plain.lower())
        others.append(plain)
    return others


def _listed(others: list[str]) -> str:
    return f" ({', '.join(others)})" if others else ""


def _body(subject: Subject, others: list[str]) -> str:
    if subject.kind is Kind.OBJECT:
        removed = ", ".join(others) or "separate pieces"
        return (
            f"Image 1 shows {_a(subject.name)}. Take it apart: remove its {removed} completely, as "
            "if they were unbolted and taken away. Draw what is left, the bare "
            f"{subject.name} body, exactly as it is in image 1: the same angle, shape, size, "
            "colors and materials. Where a removed part was, show the empty opening or bare "
            "mounting surface it left. None of the removed parts may appear anywhere."
            + _view(subject)
        )
    if subject.kind is Kind.CREATURE:
        return (
            f"Turn the {subject.name} in image 1 into its bare body: remove everything it wears, "
            f"carries or holds{_listed(others)}. Keep exactly the same body shape, proportions, "
            "pose, colors, skin, fur or scales, face and art style as in image 1." + _view(subject)
        )
    return (
        f"Turn the {subject.name} in image 1 into its bare base body for 3D modeling, shaped like "
        "the mannequin in image 2: remove all clothes, shoes, socks, gloves, hair, hats and "
        f"accessories{_listed(others)}. Keep exactly the same body shape, proportions, pose, skin "
        f"color, face and art style as the {subject.name} in image 1, completely bald, with "
        "smooth simple bare skin like a doll, without anatomical details, and simple bare hands "
        "and feet." + _view(subject)
    )


def _head(subject: Subject) -> str:
    return (
        f"Show only the head of the {subject.name} in image 1, completely bald: a smooth bald "
        "scalp with the natural head shape, with no hair at all and nothing on or attached to the "
        "head (no hat, helmet, hood, headband, earring, glasses or mask). Keep exactly the same "
        "face, eyes, eyebrows, nose, mouth, expression, skin and art style. If the face is "
        f"covered in image 1, draw a plain face that fits the {subject.name}. Cut cleanly at the "
        "neck, leaving only a short bare neck: no collar, clothing or shoulders." + _view(subject)
    )


def _hair(subject: Subject) -> str:
    return (
        f"From image 1, draw only the hair of the {subject.name}, by itself: exactly the same "
        "hairstyle, shape, length, volume, strands and color, like an empty wig with no head "
        "inside, with the bangs and front locks visible, and where the face would be you see the "
        "inside of the hair at the back of the head, never a face, skin or white background. No "
        "face, no head, no neck, no body, no hat, no clothes." + _view(subject)
    )


def _worn(part: str, subject: Subject, others: list[str]) -> str:
    # "As if it became invisible" and the sleeve rule keep worn items in the pose of image 1;
    # without them most dresses came out with their sleeves hanging down (real PC tests).
    name = subject.name
    return (
        f"Image 1 shows {_a(name)}. Draw only its {part}, exactly as it is on the {name} in "
        f"image 1, as if the {name} became invisible: the same pose, the same angle and the same "
        "direction as in image 1. Every sleeve, leg and strap keeps exactly the direction and "
        "angle of the limb inside it in image 1 (arms held out to the sides make sleeves held out "
        "to the sides); never lower the sleeves, fold it, hang it or lay it flat. Copy it from "
        "image 1: exactly the same design, shape, proportions, colors, materials and details, in "
        "the same art style. Nothing is inside it: no skin, head, arms, hands, legs or feet. If it "
        "is held, no hand holds it. If it is one of a pair, draw only one. "
        + _whole(part, subject, others)
    )


def _piece(part: str, subject: Subject, others: list[str]) -> str:
    # "Take it apart and keep only" isolates a piece; "draw only its X" brought back the whole
    # object for an axe handle and a lantern handle (real PC tests).
    pieces = [other for other in others if part_role(other) is not Role.BODY]
    removed = (
        f"remove the {', '.join(pieces)} and everything else"
        if pieces
        else "remove everything else"
    )
    return (
        f"Image 1 shows {_a(subject.name)}. Take it apart and keep only its {part}: {removed}, "
        f"so that only the {part} is left. Draw the {part} by itself, exactly as it is in image 1: "
        "the same angle, shape, proportions, colors, materials, details and art style, including "
        "what was hidden behind the removed pieces. If there are several of them, draw only one."
        + _view(subject)
    )


def _a(name: str) -> str:
    return f"an {name}" if name[:1].lower() in "aeiou" else f"a {name}"


def _whole(part: str, subject: Subject, others: list[str]) -> str:
    return (
        f"Draw the whole {part} as one complete piece, including what is hidden behind other "
        f"things in image 1. The picture shows only the {part}: not the {subject.name} and none "
        f"of its other pieces{_listed(others)}." + _view(subject)
    )


def parse_suggestion(text: str | None) -> Suggestion:
    lines = [line for line in (text or "").splitlines() if line.strip()]
    subject = _subject(lines[0]) if lines else None
    if subject is not None:
        lines = lines[1:]
    names: list[str] = list(_ADDED[subject.kind]) if subject is not None else []
    seen = {name.lower() for name in names}
    for line in lines:
        name = _LIST_MARK.sub("", line).strip().strip(".,;:").strip()
        name = plain_name(name) if name else ""
        if not name or len(name) >= _MAX_NAME_LENGTH or name.lower() in seen:
            continue
        name = name[0].upper() + name[1:]
        if not _kept(name, subject):
            continue
        seen.add(name.lower())
        names.append(name)
    # A creature or object with nothing to take off goes to 3D whole: redrawing its "body" alone
    # only changed it (an owl came back as another owl in real PC tests).
    if (
        subject is not None
        and subject.kind is not Kind.PERSON
        and names == list(_ADDED[subject.kind])
    ):
        names = []
    return Suggestion(subject, tuple(names[:MAX_SUGGESTED]))


def _kept(name: str, subject: Subject | None) -> bool:
    role = part_role(name)
    last = name.lower().split()[-1]
    if subject is None:
        return role is Role.ITEM
    if subject.kind is Kind.OBJECT:
        return role is not Role.BODY and last not in _DETAILS
    if role is Role.HAIR:
        return True
    return role is Role.ITEM and last not in _ANATOMY and last not in _DETAILS


def _subject(line: str) -> Subject | None:
    head, _, tail = _LIST_MARK.sub("", line).partition("|")
    word = (tail or head).strip().strip(".:").upper()
    try:
        kind = Kind(word)
    except ValueError:
        return None
    name = plain_name(head.strip().strip(".:")) if tail else ""
    if not name or len(name) >= _MAX_SUBJECT_LENGTH or name.upper() == kind.value:
        name = {Kind.PERSON: "character", Kind.CREATURE: "creature", Kind.OBJECT: "object"}[kind]
    return Subject(name.lower(), kind)
