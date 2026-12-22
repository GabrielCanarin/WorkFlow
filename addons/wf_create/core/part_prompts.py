# Every sentence the Parts card sends to the AIs: the suggestion, the questions the vision model
# answers, and the image editor's prompts. One plain template per kind of part, never per subject;
# the editor copies the part from the image itself, since written descriptions of it brought wrong
# colors and shapes into the drawing (real PC tests).
import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum

MAX_SUGGESTED = 8
_MAX_NAME_LENGTH = 40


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
# Body parts every person or animal has: a row named for one (a fox girl's ears) is still taken
# off a body or a head by its drawing prompt, but erasing it alone afterwards took the head with
# the ears (real PC test).
_OWN_ANATOMY = frozenset(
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
        "eye",
        "eyes",
        "ear",
        "ears",
        "nose",
        "mouth",
        "tooth",
        "teeth",
        "neck",
        "torso",
        "belly",
    ]
)
# The model lists anatomy and surface details even when told not to (real PC tests), so the code
# drops a name whose last word is one of them.
ANATOMY = _OWN_ANATOMY | frozenset(
    [
        "wing",
        "wings",
        "tail",
        "tails",
        "beak",
        "horn",
        "horns",
        "claw",
        "claws",
        "paw",
        "paws",
        "fur",
        "tentacle",
        "tentacles",
        "antenna",
        "antennae",
        "antennas",
        "whisker",
        "whiskers",
        "fin",
        "fins",
        "scale",
        "scales",
        "feather",
        "feathers",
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
_LIST_SPLIT = re.compile(r"[,\n;]")
_ARTICLE = re.compile(r"^(?:a|an|the|her|his|its|their)\s+")
_NOTHING = frozenset(["none", "no", "nothing", "n/a"])


def own_anatomy(name: str) -> bool:
    return name.lower().split()[-1] in _OWN_ANATOMY


def part_role(name: str) -> Role:
    key = " ".join(name.lower().split())
    return next((role for role, names in _ROLE_NAMES.items() if key in names), Role.ITEM)


def plain_name(name: str) -> str:
    # Colour words bias the drawing, but the last word names the part ("tail light" stays).
    *words, last = name.split() or [""]
    return " ".join([word for word in words if not _COLORS.fullmatch(word)] + [last])


def distinct(names: Iterable[str]) -> list[str]:
    # One name per thing. Read from the picture and from the card, one thing comes under two names
    # ("top" and "crop top"), and was asked about and erased twice; the shorter one covers both.
    # "Belt pouch" is not a belt, so only names that end in the same word are compared.
    things = []
    for name in dict.fromkeys(names):
        words = [singular(word) for word in name.lower().split()]
        things.append((name, words[-1], frozenset(words)))
    return [
        name
        for index, (name, end, words) in enumerate(things)
        if not any(
            end == other_end and (other < words or (other == words and place < index))
            for place, (_, other_end, other) in enumerate(things)
        )
    ]


SUBJECT_QUESTION = (
    "What is the main subject of this picture? Answer in one line: what it is in 2 to 4 English "
    "words, then ' | ', then PERSON if it is a human or humanoid character, CREATURE if it is an "
    "animal or another creature, otherwise OBJECT."
)
WORN_QUESTION = (
    "List everything this character wears, holds or carries, from the top of the head down to "
    "the feet: every piece of clothing, armor, cloth, strap, belt, sock, stocking, glove, "
    "jewelry, and every held or carried item. Write only short names separated by commas."
)
_LOOK = " Plain white background, soft even light, no shadow, no floor, no text."
# The judge is a small vision model: it misses small hands on a whole picture but finds them in
# close-ups, and it answers yes or no far better than it describes what is wrong (real PC tests).
YES_NO = " Answer only YES or NO."


def near_question(part: str) -> str:
    return (
        f"Which other items touch, cover or overlap the {part} in this picture? Write only short "
        "names separated by commas, or NONE."
    )


def piece_of_question(item: str, part: str) -> str:
    return (
        f"In this picture, is the {item} a piece of the {part} itself (attached to it or part of "
        "the same garment or object)?" + YES_NO
    )


def worn_question(part: str) -> str:
    # Asked only whether it was worn rather than held or carried, the vision model said yes for a
    # knife in a sheath on a ninja's leg, so it was drawn like clothing (real PC test).
    return (
        f"Is the {part} clothing, armor, shoes or jewelry worn on the body, rather than a tool, "
        "weapon, bag or other object that is held, carried or strapped on, or a part that grows "
        "from the body?" + YES_NO
    )


def item_prompt(subject: Subject, part: str, erase: tuple[str, ...], worn: bool) -> str:
    # "Erase everything else and keep only the part in place" kept the pose and angle of tails,
    # sleeves and swords; "draw the part" or "extract the part" curled tails and dropped sleeves.
    if subject.kind is Kind.OBJECT:
        return _object_piece(subject, part, erase)
    removed = ", ".join(erase) or "everything else"
    prompt = (
        f"Erase the {subject.name} from image 1 and keep ONLY the {part}, in exactly the same "
        f"place, pose, size and shape as in image 1. Erase the body and the {removed}. The "
        f"{part}: copy it exactly as it looks in image 1, with the same outline, colors, materials "
        "and every detail, adding no piece it does not have there. Anything that was in front of "
        f"the {part} is removed, and the {part} behind it is completed the way it continues, "
        "never with the removed things painted on it."
    )
    if worn:
        prompt += (
            f" It keeps exactly the shape it has on the body in image 1. Where the body was inside "
            f"it, show the dark inside lining of the {part}: every opening is empty, no skin "
            "anywhere."
        )
    return prompt + _LOOK


def _object_piece(subject: Subject, part: str, erase: tuple[str, ...]) -> str:
    # "Take it apart and keep only" isolates a piece; "draw only its X" brought back the whole
    # object for an axe handle and a lantern handle (real PC tests).
    removed = (
        f"remove the {', '.join(erase)} and everything else"
        if erase
        else ("remove everything else")
    )
    return (
        f"Image 1 shows {_a(subject.name)}. Take it apart and keep only its {part}: {removed}, so "
        f"that only the {part} is left, in exactly the same place, angle and size as in image 1. "
        f"Copy the {part} exactly as it looks in image 1, with the same shape, colors, materials "
        "and every detail, including what was hidden behind the removed pieces. If there are "
        "several of them, keep only one." + _LOOK
    )


def body_prompt(subject: Subject, erase: tuple[str, ...], skin: str = "") -> str:
    removed = f" ({', '.join(erase)})" if erase else ""
    if subject.kind is Kind.OBJECT:
        pieces = ", ".join(erase) or "separate pieces"
        return (
            f"Image 1 shows {_a(subject.name)}. Take it apart: remove its {pieces} completely, as "
            "if they were unbolted and taken away. Keep what is left, the bare "
            f"{subject.name} body, exactly as it is in image 1: the same place, angle, shape, "
            "size, colors and materials. Where a removed part was, show the empty opening or bare "
            "mounting surface it left. None of the removed parts may appear anywhere." + _LOOK
        )
    if subject.kind is Kind.PERSON:
        # "A toy figure" gives the plain base body a 3D artist starts from instead of drawn
        # muscles. A color no person is born with has to be named: told only "the same color as
        # the skin that shows", a green ninja came back pink in every drawing (real PC tests).
        colored = f"{skin} skin, the same color as" if skin else "skin in the same color as"
        return (
            f"Remove everything the {subject.name} in image 1 wears, carries or holds{removed}. "
            f"Show its bare body: the same body shape, proportions and pose, with smooth simple "
            f"{colored} the skin that shows in image 1, like a toy figure with no anatomical "
            "details. Keep the face exactly as it is. Same front view." + _LOOK
        )
    return (
        f"Turn the {subject.name} in image 1 into its bare body: remove everything it wears, "
        f"carries or holds{removed}. Keep exactly the same body shape, proportions, pose, colors, "
        "skin, fur or scales, face and art style as in image 1. Same front view." + _LOOK
    )


def complete_prompt(part: str, worn: bool, shape: str = "") -> str:
    # For a part cut out of the picture, with its own pixels locked: the editor only fills what
    # the things in front of it hid. One of a pair is cut, so the prompt names one.
    one = singular(part).lower()
    prompt = _completed(one)
    if shape:
        # Left to guess the shape of a part that hardly shows, the editor drew a round shield
        # behind a knight as a teardrop (real PC test).
        prompt += f" The whole {one} is {shape}."
    if worn:
        # Told only of the lining, the editor painted it where a belt crossed an armor and where
        # the legs crossed a dress (real PC tests).
        prompt += (
            f" Where something crossed in front of it, continue the {one} in its own material and "
            "pattern. Its openings, where the body went in, show the dark inside lining, with no "
            "skin anywhere."
        )
    return prompt + _LOOK


def product_prompt(part: str) -> str:
    # The last drawing of a part completed from its cut-out: it still had the slant it had in the
    # picture and the edges the cut gave it, a sword held aslant with a second guard where the
    # hand was, a wheel with the flat side the car's body cut into it. Shown on its own as a
    # product photo, each came out whole and facing the camera, its look unchanged (real PC
    # tests).
    one = singular(part).lower()
    return (
        f"Show the {one} from image 1 on its own as a product photo: whole, centered and facing "
        "the camera. Keep its colors, materials and details." + _LOOK
    )


def clean_prompt(part: str) -> str:
    # Drawn lightly over hair or a body completed around its locked pixels, where the copied
    # pixels and the drawn ones met in stair-steps, seams and specks. Asked to remove stray bits
    # that were not part of it, the editor took the crest off a knight's tabard in 1 of 13 tries;
    # asked to keep its prints, it printed letters on a plain belt (real PC tests).
    one = singular(part).lower()
    return (
        f"Clean up image 1: keep the same {one} with the same shape, pose, colors, materials and "
        "details. Make every edge smooth and clean, with no specks, seams or jagged steps." + _LOOK
    )


def mend_prompt(part: str) -> str:
    # The last drawing of a worn part: the rips and loose threads painted on it, and those the
    # editor adds in the same style, become holes and loose bits in 3D. Cleaned with the prompt
    # above, a witch's hat and dress kept theirs; asked for a "brand new" one with nothing on
    # what to keep, the hat lost its ribbon and the dress came back seen from behind. A helmet,
    # an armor with a crest, a glove, a belt and a boot kept their details; a cloth mask came
    # back with two small holes it never had (real PC tests).
    one = singular(part).lower()
    return (
        f"Mend image 1: show the same {one} whole and like new, with the same shape, pose, "
        "colors, materials and details. Close every tear, hole and slit with its own material "
        "and take off every loose thread. Make every edge smooth and clean." + _LOOK
    )


def _completed(one: str) -> str:
    return (
        f"Image 1 shows {_a(one)} cut out of a picture, with gaps where other things were in "
        f"front of it. Complete it into one whole {one}: fill the gaps and missing pieces the "
        f"way the {one} continues. Change nothing that is already drawn and add nothing else."
    )


def head_prompt(subject: Subject) -> str:
    # The head is drawn once with its hair; the bald head and the hair alone both come from it, so
    # neither is drawn straight from the whole figure (which kept the hair on the bald head).
    return (
        f"Show only the head of the {subject.name} in image 1, with its hair exactly as it is, but "
        "with nothing on the head: no hat, helmet, hood, headband or mask. Keep exactly the same "
        "face, eyes, expression, hairstyle, hair color, skin and art style. If the face is covered "
        f"in image 1, draw a plain face that fits the {subject.name}. Cut cleanly at the neck: no "
        "collar, clothing, armor or shoulders. Front view, the whole head and hair centered with "
        "white space around it." + _LOOK
    )


def uncover_prompt(subject: Subject) -> str:
    # Run on the drawn head: from the whole figure the editor keeps a full mask as the face (real
    # PC test), but asked alone on the head it takes the mask off.
    # Image 2 is the whole figure: alone, "a natural face" came back as a realistic adult on a
    # stylised child (real PC test).
    return (
        f"Take off everything the {subject.name} in image 1 wears on the head and face: remove the "
        "whole mask, hat, helmet or hood, with everything attached to it, and draw the face that "
        f"was hidden under it, with its own skin, eyes, nose and mouth, and no clothes. It is the "
        f"face of the {subject.name} in image 2: the same art style, rendering, age and "
        "proportions. Any part of the face already showing in image 1 stays exactly as it is. "
        "Keep the hair, head shape and skin color exactly the same." + _LOOK
    )


def figure_hair_prompt(subject: Subject) -> str:
    # Long hair is drawn from the whole figure: from the drawn head it was cut at the shoulders.
    return (
        f"Erase the face, head, ears, neck and the whole body of the {subject.name} in image 1, "
        "with everything it wears, and keep ONLY its hair, in exactly the same place, shape, full "
        "length down to its ends, volume, strands and color. Draw it like an empty wig with no "
        "head or body inside: where the face, head and body were you see the dark inside of the "
        "hair at the back, never skin or a face." + _LOOK
    )


BALD_PROMPT = (
    "Make the person in image 1 completely bald: remove all of the hair, showing a smooth bald "
    "scalp with the natural round head shape and the ears. Keep the face, eyes, eyebrows, "
    "expression, skin, body, pose and art style exactly the same. Change nothing else." + _LOOK
)
HAIR_PROMPT = (
    "Erase the face, head, ears and neck of the person in image 1 and keep ONLY the hair, in "
    "exactly the same place, shape, length, volume, strands and color. Draw it like an empty wig "
    "with no head inside: the bangs and front locks stay visible, and where the face and scalp "
    "were you see the dark inside of the hair at the back, never a face or skin." + _LOOK
)


def cleanup_prompt(subject: Subject, part: str) -> str:
    # Worn items kept hands in open sleeves and skin in cutouts in about half of the drawings; a
    # second edit of the drawn item removes them and keeps the rest (real PC tests). Any color:
    # a green ninja's mask kept his face and his gloves his hands.
    return (
        f"Image 1 shows {_a(part)} on an invisible {subject.name}. Erase every visible bit of skin "
        "and body, whatever its color: the face, eyes and head inside it, the hands at the ends of "
        "the sleeves, and any skin, arms, legs or feet at the "
        "neckline, shoulders, cutouts or openings. Each opening ends empty, and where skin was, "
        f"show the inside lining of the {part}. Change nothing else: keep the same shape, pose, "
        "colors and details." + _LOOK
    )


def skin_question(part: str) -> str:
    return (
        f"This is a close-up of part of {_a(part)}. Is there a hand, fingers, a face, eyes or bare "
        "skin of any color in it?" + YES_NO
    )


def broken_question(part: str) -> str:
    # Asked of a worn part completed where something crossed it: it found 6 of 7 armors drawn open
    # or with a hole, and none of 12 good parts (real PC test). "Is it whole?" was always NO.
    return (
        f"Is the {singular(part).lower()} in this picture broken, with a hole, a gap or a missing "
        "piece?" + YES_NO
    )


def fingers_question(part: str) -> str:
    return f"Do fingers stick out of the {part} in this picture?" + YES_NO


def erase_prompt(item: str) -> str:
    # The short fix for something that should not be in a drawing: only that thing goes.
    return (
        f"Erase the {item} from image 1 completely, and fill where it was the way the rest "
        "continues. Keep everything else exactly as it is." + _LOOK
    )


def item_question(item: str) -> str:
    return f"Is there {_a(item)} anywhere in this picture?" + YES_NO


def shown_question(part: str) -> str:
    return f"Does this picture show {_a(part.lower())}?" + YES_NO


def color_question(part: str) -> str:
    return (
        f"Left: the original. Right: {_a(part)} drawn alone. Does the right {part} have the same "
        f"colors as the {part} in the original on the left?" + YES_NO
    )


def missing_question(part: str) -> str:
    return (
        f"Left: the original. Right: {_a(part)} drawn alone. Is a piece of the {part} missing or "
        "cut off on the right, compared with the left?" + YES_NO
    )


# Plural names of things that are one piece, so they are never split into "one of them".
_ONE_PIECE = frozenset(
    ["pants", "shorts", "trousers", "jeans", "leggings", "tights", "overalls", "glasses", "goggles"]
)


_ES_PLURALS = ("ches", "shes", "xes", "sses", "zzes")


def singular(name: str) -> str:
    # One of a pair or set ("boots" -> "boot", "foxy ears" -> "foxy ear") for the keep-one step.
    *words, last = name.split() or [""]
    lowered = last.lower()
    if lowered in _ONE_PIECE or not lowered.endswith("s") or lowered.endswith(("ss", "us")):
        return name
    if lowered.endswith("ies"):
        last = last[:-3] + "y"
    elif lowered.endswith(_ES_PLURALS):
        last = last[:-2]
    else:
        last = last[:-1]
    return " ".join([*words, last])


def locate_question(part: str) -> str:
    return (
        f"Locate the {part} in this image. Answer only with its bounding box as [x1, y1, x2, y2] "
        "in 0 to 1000 coordinates."
    )


def copies_question(one: str) -> str:
    return (
        f"Does this picture show two or more copies of the same {one} (such as a left and a right "
        "one)?" + YES_NO
    )


def better_side_question(one: str) -> str:
    return (
        f"Which {one} is more complete and less hidden, the LEFT one or the RIGHT one? Answer only "
        "LEFT or RIGHT."
    )


def keep_one_prompt(one: str, side: str) -> str:
    # Erasing the other copies keeps the chosen one exactly as drawn (real PC tests: boots, ears).
    other = "left" if side == "right" else "right"
    return (
        f"Erase the {other} {one} completely and paint its place plain white. Keep only the "
        f"{side} {one}, exactly as it is: same position, size, shape, colors and details. Only one "
        f"{one} remains, on a plain white background."
    )


HAIR_QUESTION = "Is there any hair on this head?" + YES_NO
FACE_QUESTION = (
    "This is a close-up of part of a wig. Is there a human face, eye, nose, mouth or bare skin in "
    "it?" + YES_NO
)
COVERED_QUESTION = (
    "Is there a mask, hat, helmet, hood, armor, collar or clothing in this picture?" + YES_NO
)
DRESSED_QUESTION = (
    "Is this body wearing any clothes, armor, shoes, socks, hat, helmet or jewelry?" + YES_NO
)


SKIN_PROBLEM = "skin"
FINGERS_PROBLEM = "fingers"
HAIR_PROBLEM = "hair"
COLOR_PROBLEM = "color"
MISSING_PROBLEM = "missing"
DRESSED_PROBLEM = "dressed"
COVERED_PROBLEM = "covered"
GONE_PROBLEM = "gone"
BROKEN_PROBLEM = "broken"
ITEM_PROBLEM = "item:"


def fix_sentence(problem: str, part: str) -> str:
    # Each problem the judge can find has one fixed sentence for the next drawing.
    if problem.startswith(ITEM_PROBLEM):
        item = problem.removeprefix(ITEM_PROBLEM)
        return f" The {item} must be erased completely and must not appear anywhere."
    return {
        COLOR_PROBLEM: f" The {part} keeps exactly the same colors as in image 1.",
        MISSING_PROBLEM: f" Draw the whole {part}, complete, with no piece missing or cut off.",
        DRESSED_PROBLEM: " Nothing may be worn: no clothes, armor, shoes, socks or jewelry.",
        COVERED_PROBLEM: (
            " Nothing may cover the face, head or neck: no mask, hat, helmet, hood, collar or "
            "clothes; the bare face shows."
        ),
    }.get(problem, "")


def _a(name: str) -> str:
    return f"an {name}" if name[:1].lower() in "aeiou" else f"a {name}"


# Hair cut out of the picture has a hole where the face was; drawn as a wig, the back of the hair
# shows through it instead of a new face.
WIG_PROMPT = (
    _completed("hair") + " Draw it like an empty wig: where the head and face were, show the dark "
    "inside of the hair at the back, with no face and no skin." + _LOOK
)


def parse_items(text: str | None) -> list[str]:
    # A list answer from the vision model: items in lower case, without marks or articles.
    found: list[str] = []
    for raw in _LIST_SPLIT.split(text or ""):
        item = _ARTICLE.sub("", _LIST_MARK.sub("", raw).strip(" .").lower())
        if item and item not in _NOTHING and item not in found and len(item) < _MAX_NAME_LENGTH:
            found.append(item)
    return found


def parse_suggestion(text: str | None) -> Suggestion:
    lines = [line for line in (text or "").splitlines() if line.strip()]
    subject = parse_subject(lines[0]) if lines else None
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
    return role is Role.ITEM and last not in ANATOMY and last not in _DETAILS


SKIN_COLOR_QUESTION = (
    "What color is this character's skin where it shows? Answer with the color only, in one or "
    "two words."
)
_PLAIN_WORDS = re.compile(r"[a-z]+(?: [a-z]+)?")
_NO_ANSWER = frozenset(["none", "no", "unknown", "hidden", "covered", "not visible"])
# The editor keeps a person's own skin tone by itself, and naming one overdoes it: "pale pink"
# turned a pale boy bubblegum pink (real PC test).
_HUMAN_TONE = re.compile(
    r"fair|pale|light|medium|tan|tanned|beige|peach|pink|rosy|cream|ivory|olive|brown|dark|black"
)


def skin_color(answer: str) -> str:
    # The color the vision model named when no person is born with it, otherwise nothing.
    color = _plain_answer(answer)
    return "" if all(_HUMAN_TONE.fullmatch(word) for word in color.split()) else color


def shape_question(subject: Subject, part: str) -> str:
    return f"What shape is the {part.lower()} of this {subject.name}? Answer in one or two words."


def shape_word(answer: str) -> str:
    return _plain_answer(answer)


def _plain_answer(answer: str) -> str:
    # The one or two plain words the vision model was asked for, or nothing when it said more.
    words = answer.strip().strip(".").lower()
    return words if _PLAIN_WORDS.fullmatch(words) and words not in _NO_ANSWER else ""


def parse_subject(line: str) -> Subject | None:
    head, _, tail = _LIST_MARK.sub("", line).partition("|")
    word = (tail or head).strip().strip(".:").upper()
    try:
        kind = Kind(word)
    except ValueError:
        return None
    name = plain_name(head.strip().strip(".:")) if tail else ""
    if not name or len(name) >= _MAX_NAME_LENGTH or name.upper() == kind.value:
        name = {Kind.PERSON: "character", Kind.CREATURE: "creature", Kind.OBJECT: "object"}[kind]
    return Subject(name.lower(), kind)
